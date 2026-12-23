"""PySide6 front end."""
from __future__ import annotations

import copy

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QLocale, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QPushButton, QSpinBox, QSplitter,
    QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)
from scipy import signal

from . import theme
from .engine import HISTORY, IDLE, RUNNING, STARTING, STOPPING, Engine, RunSettings
from .waveforms import SOURCES, ChannelConfig, ChannelSignal, WaveformError, defaults

STATE_STYLE = {  # symbol, theme color
    IDLE: ("■", "idle"), STARTING: ("…", "busy"),
    RUNNING: ("▶", "ok"), STOPPING: ("…", "busy")}


def float_box(value, lo, hi, unit="", tip="", decimals=4):
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(lo, hi)
    box.setValue(value)
    box.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
    if unit:
        box.setSuffix(f" {unit}")
    box.setToolTip(tip)
    return box


class ParamForm(QWidget):
    """Editor for the parameters of one waveform type, built from its ``PARAMS``."""

    changed = Signal()

    def __init__(self, params, values):
        super().__init__()
        self.values = values  # edited in place
        self.params = params
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.rows = {}
        for p in params:
            self.rows[p.name] = self._editor(p)
            self.form.addRow("" if p.kind == "bool" else p.label, self.rows[p.name])
            label = self.form.labelForField(self.rows[p.name])
            if label:
                label.setToolTip(p.tip)
        self._update_visibility()

    def _editor(self, p):
        value = self.values[p.name]
        if p.kind == "float":
            w = float_box(value, p.lo, p.hi, p.unit, p.tip)
            w.valueChanged.connect(lambda v: self._set(p, v))
        elif p.kind == "int":
            w = QSpinBox()
            w.setRange(int(p.lo), int(p.hi))
            w.setValue(value)
            w.valueChanged.connect(lambda v: self._set(p, v))
        elif p.kind == "choice":
            w = QComboBox()
            w.addItems(p.choices)
            w.setCurrentText(value)
            w.currentTextChanged.connect(lambda v: self._set(p, v))
        elif p.kind == "bool":
            w = QCheckBox(p.label)
            w.setChecked(value)
            w.toggled.connect(lambda v: self._set(p, v))
        elif p.kind == "text":
            w = QLineEdit(value)
            w.textChanged.connect(lambda v: self._set(p, v))
        else:  # file
            w = QWidget()
            row = QHBoxLayout(w)
            row.setContentsMargins(0, 0, 0, 0)
            edit, browse = QLineEdit(value), QToolButton(text="Browse…")
            edit.textChanged.connect(lambda v: self._set(p, v))

            def pick():
                path, _ = QFileDialog.getOpenFileName(
                    self, "Waveform file", edit.text(),
                    "Waveforms (*.csv *.txt *.dat *.npy *.wav);;All files (*)")
                if path:
                    edit.setText(path)
            browse.clicked.connect(pick)
            row.addWidget(edit)
            row.addWidget(browse)
        w.setToolTip(p.tip)
        return w

    def _set(self, p, value):
        self.values[p.name] = value
        self._update_visibility()
        self.changed.emit()

    def _update_visibility(self):
        for p in self.params:
            if p.when:
                self.form.setRowVisible(self.rows[p.name], self.values[p.when[0]] == p.when[1])


class ChannelEditor(QGroupBox):
    """Waveform settings of the selected channel."""

    changed = Signal()

    def __init__(self):
        super().__init__("Waveform")
        self.cfg = None
        self.remembered = {}  # (channel, waveform) -> params
        self.waveform = QComboBox()
        self.waveform.addItems(SOURCES)
        self.level = float_box(1, 0, 100, "V")
        self.level_kind = QComboBox()
        self.level_kind.addItems(["peak", "RMS"])
        self.level_kind.setToolTip("For burst random and burst chirp, RMS is that of the burst")
        self.offset = float_box(0, -100, 100, "V")
        level_row = QHBoxLayout()
        level_row.addWidget(self.level, 1)
        level_row.addWidget(self.level_kind)

        self.box = QVBoxLayout(self)
        top = QFormLayout()
        self.description = QLabel(wordWrap=True)
        top.addRow("Type", self.waveform)
        top.addRow(self.description)
        top.addRow("Level", level_row)
        top.addRow("DC offset", self.offset)
        self.box.addLayout(top)
        self.form = None
        self.box.addStretch(1)

        self.waveform.currentTextChanged.connect(self._waveform_changed)
        self.level.valueChanged.connect(self._common_changed)
        self.offset.valueChanged.connect(self._common_changed)
        self.level_kind.currentIndexChanged.connect(self._common_changed)

    def edit(self, name, cfg):
        self.name, self.cfg = name, None  # no write-back while the widgets are filled
        self.setTitle(f"Waveform on {name}")
        self.waveform.setCurrentText(cfg.waveform)
        self.level.setValue(cfg.level)
        self.level_kind.setCurrentIndex(int(cfg.level_is_rms))
        self.offset.setValue(cfg.offset)
        self.cfg = cfg
        self._build_form()

    def _build_form(self):
        if self.form:
            self.box.removeWidget(self.form)
            self.form.hide()
            self.form.deleteLater()
        self.form = ParamForm(SOURCES[self.cfg.waveform].PARAMS, self.cfg.params)
        self.form.changed.connect(self._params_changed)
        self.description.setText(SOURCES[self.cfg.waveform].description)
        self.box.insertWidget(1, self.form)
        self._update_level_enabled()

    def _update_level_enabled(self):
        on = self.cfg.params.get("normalise", True)
        self.level.setEnabled(on)
        self.level_kind.setEnabled(on)

    def _params_changed(self):
        self._update_level_enabled()
        self.changed.emit()

    def _waveform_changed(self, label):
        if self.cfg is None:
            return
        self.remembered[self.name, self.cfg.waveform] = self.cfg.params
        self.cfg.waveform = label
        self.cfg.params = copy.copy(self.remembered.get((self.name, label)) or defaults(label))
        self._build_form()
        self.changed.emit()

    def _common_changed(self):
        if self.cfg is None:
            return
        self.cfg.level = self.level.value()
        self.cfg.level_is_rms = self.level_kind.currentIndex() == 1
        self.cfg.offset = self.offset.value()
        self.changed.emit()


class Plot(pg.PlotWidget):
    """Single trace with a crosshair readout."""

    def __init__(self, title, x, xunit, y, yunit, log_x=False):
        super().__init__()
        self.base_title, self.log_x, self.units = title, log_x, (xunit, yunit)
        self.ink = theme.LIGHT.ink
        self.axis_labels = {"bottom": f"{x} ({xunit})", "left": f"{y} ({yunit})"}
        for side in self.axis_labels:
            self.getAxis(side).enableAutoSIPrefix(False)
        self.showGrid(x=True, y=True, alpha=0.15)
        self.setLogMode(x=log_x)
        self.curve = self.plot()
        self.curve.setDownsampling(auto=True, method="peak")
        self.curve.setClipToView(True)
        self.cross = pg.InfiniteLine(angle=90)
        self.cross.hide()
        self.addItem(self.cross, ignoreBounds=True)
        self.data = np.zeros(0), np.zeros(0)
        self.scene().sigMouseMoved.connect(self._hover)

    def set_theme(self, colors):
        self.ink = colors.ink
        self.setBackground(colors.plot)
        for side, text in self.axis_labels.items():
            self.setLabel(side, text, color=colors.ink)
            self.getAxis(side).setPen(colors.ink)
            self.getAxis(side).setTextPen(colors.ink)
        self.curve.setPen(pg.mkPen(colors.line, width=1))
        self.cross.setPen(pg.mkPen(colors.ink, style=Qt.PenStyle.DashLine))
        self.setTitle(self.base_title, color=self.ink, size="10pt")

    def show_data(self, x, y, title):
        self.base_title, self.data = title, (x, y)
        self.curve.setData(x, y)
        if not self.cross.isVisible():
            self.setTitle(title, color=self.ink, size="10pt")

    def _hover(self, pos):
        x, y = self.data
        inside = len(x) and self.plotItem.vb.sceneBoundingRect().contains(pos)
        self.cross.setVisible(bool(inside))
        title = self.base_title
        if inside:
            at = self.plotItem.vb.mapSceneToView(pos).x()
            i = min(np.searchsorted(x, 10 ** at if self.log_x else at), len(x) - 1)
            self.cross.setPos(np.log10(x[i]) if self.log_x else x[i])
            title += f"   [{x[i]:.5g} {self.units[0]}, {y[i]:.4g} {self.units[1]}]"
        self.setTitle(title, color=self.ink, size="10pt")

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.cross.hide()
        self.setTitle(self.base_title, color=self.ink, size="10pt")


class MainWindow(QMainWindow):
    engine_state = Signal()
    engine_error = Signal(str)

    def __init__(self, backend, settings=None):
        """``settings`` is an optional QSettings in which the theme choice is remembered."""
        super().__init__()
        self.settings = settings
        self.setLocale(QLocale.c())
        self.setWindowTitle(f"cDAQ function generator: {backend.name}")
        self.backend = backend
        # Signals carry the worker thread's callbacks over to the GUI thread.
        self.engine = Engine(backend, lambda s: self.engine_state.emit(), self.engine_error.emit)
        self.engine_state.connect(self._state_changed)
        self.engine_error.connect(self._show_error)
        self.channels = []
        self.configs = {}  # channel name -> ChannelConfig
        self.running_names, self.applied = [], []
        self.after_stop = None  # action to take once the current run has ended

        self._build()
        saved = settings.value("theme") if settings else None
        self.theme_box.setCurrentText(saved if saved in theme.CHOICES else theme.SYSTEM)
        self._apply_theme()
        self.theme_box.currentTextChanged.connect(self._theme_chosen)
        QApplication.styleHints().colorSchemeChanged.connect(self._system_theme_changed)
        self.preview_timer = QTimer(self, singleShot=True, interval=250)
        self.preview_timer.timeout.connect(self._update_preview)
        self.live_timer = QTimer(self, interval=200)
        self.live_timer.timeout.connect(self._update_live)
        self.rescan()
        self._state_changed()

    # --- construction ---

    def _build(self):
        self.start_btn = QPushButton("Start", clicked=self.start)
        self.stop_btn = QPushButton("Stop", clicked=self.stop)
        self.restart_btn = QPushButton("Restart", clicked=self.restart)
        self.reset_btn = QPushButton("Reset", clicked=self.reset)
        self.abort_btn = QPushButton("Stop now (no ramp)", clicked=self.abort)
        self.apply_btn = QPushButton("Apply changes", clicked=self.apply)
        self.start_btn.setToolTip("Start output on the ticked channels (F5)")
        self.stop_btn.setToolTip("Ramp to 0 V, clear the task, write 0 V (Esc)")
        self.restart_btn.setToolTip("Stop, then start again from the beginning")
        self.reset_btn.setToolTip(
            "Stop if running, clear errors, look for channels again and write 0 V to the ticked "
            "channels.\nThis does not reset the DAQ device, so other programs are unaffected.")
        self.abort_btn.setToolTip("Drop queued output and go straight to 0 V")
        self.apply_btn.setToolTip("Crossfade the running output to the edited settings")
        self.state_label = QLabel()
        bar = QHBoxLayout()
        for b in (self.start_btn, self.stop_btn, self.restart_btn, self.reset_btn,
                  self.apply_btn, self.abort_btn):
            b.setMinimumHeight(34)
            bar.addWidget(b)
        bar.addStretch(1)
        bar.addWidget(self.state_label)
        self.theme_box = QComboBox()
        self.theme_box.addItems(theme.CHOICES)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Theme"))
        bar.addWidget(self.theme_box)
        QShortcut(QKeySequence("F5"), self, self.start)
        QShortcut(QKeySequence("Esc"), self, self.stop)

        self.error_label = QLabel(wordWrap=True)
        self.error_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.error_label.hide()

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Channel", "Module", "Waveform"])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.currentCellChanged.connect(self._select)
        self.copy_btn = QPushButton("Copy waveform to all ticked", clicked=self.copy_to_ticked)
        chan_box = QGroupBox("Output channels (tick to use, select to edit)")
        lay = QVBoxLayout(chan_box)
        lay.addWidget(self.table)
        lay.addWidget(self.copy_btn)

        self.rate = float_box(10_000, 100, 1e6, "S/s", decimals=1,
                              tip="Shared by all channels. The hardware may round it.")
        self.limit = float_box(10, 0.001, 100, "V", decimals=3,
                               tip="Settings whose peak exceeds ± this value are refused")
        self.ramp = float_box(0.1, 0, 60, "s", decimals=3,
                              tip="Fade in, fade out, and crossfade when applying changes.\n"
                                  "Set 0 to play single-shot waveforms with an unmodified start.")
        self.latency = float_box(0.5, 0.05, 10, "s", decimals=2,
                                 tip="Signal queued ahead of the output. Stop and Apply take "
                                     "effect after this delay.\nRaise it if you get underflow "
                                     "errors.")
        self.block = QSpinBox()
        self.block.setRange(0, 1_000_000)
        self.block.setSpecialValueText("Auto")
        self.block.setSuffix(" samples")
        self.block.setStepType(QSpinBox.StepType.AdaptiveDecimalStepType)
        self.block.setToolTip("Samples per channel generated and written at a time.\n"
                              "Auto (0) is a fifth of the buffer. Very small blocks can cause "
                              "underflow errors.")
        self.timing = QLabel(wordWrap=True)
        out_box = QGroupBox("Output")
        form = QFormLayout(out_box)
        form.addRow("Sample rate", self.rate)
        form.addRow("Output limit ±", self.limit)
        form.addRow("Ramp time", self.ramp)
        form.addRow("Block size", self.block)
        form.addRow("Buffer", self.latency)
        form.addRow(self.timing)
        for w in (self.rate, self.ramp, self.block, self.latency):
            w.valueChanged.connect(self._show_timing)
        self._show_timing()

        self.editor = ChannelEditor()
        self.editor.changed.connect(self._edited)

        left = QWidget()
        lay = QVBoxLayout(left)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(chan_box, 1)
        lay.addWidget(out_box)
        lay.addWidget(self.editor, 1)

        self.time_plot = Plot("", "Time", "s", "Output", "V")
        self.psd_plot = Plot("", "Frequency", "Hz", "PSD", "dB re 1 V²/Hz", log_x=True)
        self.window = float_box(0.1, 0.001, HISTORY, "s", decimals=3)
        self.window.valueChanged.connect(self._edited)
        self.info = QLabel(wordWrap=True)
        row = QHBoxLayout()
        row.addWidget(self.info, 1)
        row.addWidget(QLabel("Time window"))
        row.addWidget(self.window)
        right = QWidget()
        lay = QVBoxLayout(right)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(row)
        lay.addWidget(self.time_plot, 1)
        lay.addWidget(self.psd_plot, 1)
        self.rate.valueChanged.connect(self._edited)
        self.limit.valueChanged.connect(self._edited)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([400, 800])
        central = QWidget()
        lay = QVBoxLayout(central)
        lay.addLayout(bar)
        lay.addWidget(self.error_label)
        lay.addWidget(split, 1)
        self.setCentralWidget(central)
        self.resize(1200, 820)

    # --- theme ---

    def _apply_theme(self):
        self.colors = c = theme.apply(QApplication.instance(), self.theme_box.currentText())
        self.error_label.setStyleSheet(f"background:{c.error_bg};color:{c.error_text};"
                                       f"padding:6px;border:1px solid {c.error_border}")
        self.centralWidget().setStyleSheet(theme.tick_box_style(c))
        self.start_btn.setStyleSheet(theme.colored_button_style(c, "#1a7f37"))
        self.stop_btn.setStyleSheet(theme.colored_button_style(c, "#b42318"))
        self.time_plot.set_theme(c)
        self.psd_plot.set_theme(c)
        self._show_state()

    def _theme_chosen(self, choice):
        if self.settings:
            self.settings.setValue("theme", choice)
        self._apply_theme()

    def _system_theme_changed(self, *_):
        if self.theme_box.currentText() == theme.SYSTEM:
            self._apply_theme()

    # --- channels ---

    def rescan(self):
        """List the channels again, keeping ticks and settings. Returns False on failure."""
        ticked, current = set(self.ticked_names()), self.table.currentRow()
        try:
            self.channels = self.backend.list_channels()
        except Exception as exc:
            self.channels = []
            self._show_error(f"Cannot list NI-DAQmx devices: {exc}")
            ok = False
        else:
            ok = bool(self.channels)
            if not ok:
                self._show_error("No voltage output channels found. Check NI MAX, then press Reset.")
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.channels))
        for i, ch in enumerate(self.channels):
            self.configs.setdefault(ch.name, ChannelConfig())
            item = QTableWidgetItem(ch.name)
            item.setCheckState(Qt.CheckState.Checked if ch.name in ticked
                               else Qt.CheckState.Unchecked)
            self.table.setItem(i, 0, item)
            self.table.setItem(i, 1, QTableWidgetItem(f"{ch.module}, ±{ch.vmax:.3g} V"))
            self.table.setItem(i, 2, QTableWidgetItem())
        self._refresh_summaries()
        self.table.blockSignals(False)
        self.editor.setEnabled(bool(self.channels))
        if self.channels:
            row = min(max(current, 0), len(self.channels) - 1)
            self.table.setCurrentCell(row, 0)
            self._select(row)
        return ok

    def ticked(self):
        return [ch for i, ch in enumerate(self.channels)
                if self.table.item(i, 0).checkState() == Qt.CheckState.Checked]

    def ticked_names(self):
        return [ch.name for ch in self.ticked()]

    def _current(self):
        row = self.table.currentRow()
        return self.channels[row] if 0 <= row < len(self.channels) else None

    def _select(self, row, *_):
        if 0 <= row < len(self.channels):
            name = self.channels[row].name
            self.editor.edit(name, self.configs[name])
            self._edited()

    def _refresh_summaries(self):
        for i, ch in enumerate(self.channels):
            self.table.item(i, 2).setText(self.configs[ch.name].waveform)

    def copy_to_ticked(self):
        source = self._current()
        if source:
            for name in self.ticked_names():
                if name != source.name:
                    self.configs[name] = copy.deepcopy(self.configs[source.name])
            self._edited()

    def _run_settings(self):
        return RunSettings(self.rate.value(), self.ramp.value(), self.latency.value(),
                           self.block.value())

    def _show_timing(self, *_):
        s = self._run_settings()
        block, queue = s.sizes()
        self.timing.setText(f"Blocks of {block:,} samples ({block / s.rate:.3g} s), "
                            f"{queue / s.rate:.3g} s queued. "
                            f"Stop takes about {queue / s.rate + s.ramp:.2g} s.")

    def _limit(self, ch):
        return min(self.limit.value(), ch.vmax, -ch.vmin)

    # --- run control ---

    def start(self):
        if self.engine.busy:
            return
        self._clear_error()
        chans = self.ticked()
        if not chans:
            return self._show_error("Tick at least one channel first.")
        rate = self.rate.value()
        configs = [copy.deepcopy(self.configs[ch.name]) for ch in chans]
        limits = [self._limit(ch) for ch in chans]
        slowest = min(ch.max_rate for ch in chans)
        if rate > slowest:
            return self._show_error(f"Sample rate is above the module maximum of {slowest:g} S/s.")
        for ch, cfg, limit in zip(chans, configs, limits):
            try:
                ChannelSignal(cfg, rate, limit)
            except WaveformError as exc:
                return self._show_error(f"{ch.name}: {exc}")
        self.running_names, self.applied = [ch.name for ch in chans], configs
        self.engine.start(chans, configs, limits, self._run_settings())

    def stop(self):
        self.after_stop = None
        if self.engine.busy:
            self.engine.stop()

    def abort(self):
        self.after_stop = None
        if self.engine.busy:
            self.engine.stop(fade=False)

    def restart(self):
        self._stop_then(self.start)

    def reset(self):
        self._stop_then(self._reset_now)

    def _stop_then(self, action):
        if self.engine.busy:
            self.after_stop = action
            self.engine.stop()
        else:
            action()

    def _reset_now(self):
        self._clear_error()
        chans = self.ticked()
        self.rescan()
        if chans:
            try:
                self.engine.zero(chans, self.rate.value())
            except Exception as exc:
                self._show_error(f"OUTPUTS MAY NOT BE AT 0 V. {exc}")

    def apply(self):
        if self.engine.state != RUNNING:
            return
        configs = [copy.deepcopy(self.configs[n]) for n in self.running_names]
        try:
            self.engine.update(configs)
        except WaveformError as exc:
            return self._show_error(str(exc))
        self.applied = configs
        self._clear_error()
        self._update_buttons()

    # --- feedback ---

    def _show_state(self):
        state = self.engine.state
        symbol, color = STATE_STYLE[state]
        text = f"{symbol} {state}"
        if state == RUNNING:
            text += f" at {self.engine.rate:,.6g} S/s"
        self.state_label.setText(text)
        self.state_label.setStyleSheet(
            f"color:{getattr(self.colors, color)};font-size:15px;font-weight:bold")

    def _state_changed(self):
        state = self.engine.state
        self._show_state()
        self._update_buttons()
        if state == IDLE:
            self.live_timer.stop()
            self._edited()
            action, self.after_stop = self.after_stop, None
            if action:
                action()
        elif not self.live_timer.isActive():
            self.live_timer.start()

    def _update_buttons(self):
        state = self.engine.state
        idle = state == IDLE
        self.start_btn.setEnabled(idle)
        self.stop_btn.setEnabled(not idle)
        self.abort_btn.setEnabled(not idle)
        dirty = (state == RUNNING
                 and [self.configs[n] for n in self.running_names] != self.applied)
        self.apply_btn.setEnabled(dirty)
        # The hardware task is fixed while running; only waveforms can change.
        for w in (self.rate, self.limit, self.ramp, self.latency, self.block):
            w.setEnabled(idle)
        for i in range(self.table.rowCount()):
            item = self.table.item(i, 0)
            flags = item.flags() | Qt.ItemFlag.ItemIsUserCheckable
            item.setFlags(flags if idle else flags & ~Qt.ItemFlag.ItemIsUserCheckable)

    def _show_error(self, message):
        self.after_stop = None  # never restart automatically after a failure
        self.error_label.setText(message)
        self.error_label.show()

    def _clear_error(self):
        self.error_label.hide()

    def _edited(self, *_):
        self._refresh_summaries()
        self._update_buttons()
        self.preview_timer.start()

    def _live_index(self):
        ch = self._current()
        if self.engine.busy and ch and ch.name in self.running_names:
            return self.running_names.index(ch.name)
        return None

    def _update_preview(self):
        ch = self._current()
        if ch is None:
            return
        fs = self.engine.rate if self.engine.busy and self.engine.rate else self.rate.value()
        try:
            sig = ChannelSignal(self.configs[ch.name], fs, self._limit(ch))
        except WaveformError as exc:
            self.info.setText(f"⚠ {ch.name}: {exc}")
            return
        self.info.setText(f"{ch.name}: peak ≤ {sig.peak:.4g} V, "
                          f"level {sig.rms:.4g} V RMS (without offset)")
        if self._live_index() is None:
            n = min(max(int(self.window.value() * fs), 32768), 1_000_000)
            self._draw(sig.read(n), fs, ch.name, live=False)

    def _update_live(self):
        index = self._live_index()
        if index is not None and self.engine.rate:
            y = self.engine.recent(index)
            if len(y):
                self._draw(y, self.engine.rate, self._current().name, live=True)

    def _draw(self, y, fs, name, live):
        n = max(2, int(self.window.value() * fs))
        part = y[-n:] if live else y[:n]
        t = np.arange(len(part)) / fs
        kind = "output" if live else "preview"
        self.time_plot.show_data(t, part, f"{name} {kind}")
        if len(y) >= 64:
            f, p = signal.welch(y, fs, nperseg=min(len(y), 8192))
            self.psd_plot.show_data(f[1:], 10 * np.log10(p[1:] + 1e-14), f"{name} {kind} spectrum")

    # --- shutdown ---

    def shutdown(self):
        """Stop, clear and zero. Returns True once the outputs have been dealt with."""
        self.after_stop = None
        if self.engine.busy:
            self.engine.stop()
            s = self.engine.settings
            if not self.engine.join(s.ramp + s.sizes()[1] / s.rate + 10):
                self.engine.stop(fade=False)
                return self.engine.join(15)
        return True

    def closeEvent(self, event):
        self.shutdown()
        event.accept()
