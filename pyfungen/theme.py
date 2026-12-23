"""Light and dark colors for the whole application."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette

SYSTEM, LIGHT_NAME, DARK_NAME = "System", "Light", "Dark"
CHOICES = (SYSTEM, LIGHT_NAME, DARK_NAME)


@dataclass(frozen=True)
class Theme:
    window: str
    base: str  # input fields, tables
    button: str
    text: str
    disabled: str
    highlight: str
    plot: str
    ink: str  # plot axes and labels
    line: str  # plotted signal
    idle: str
    ok: str
    busy: str
    error_bg: str
    error_text: str
    error_border: str


LIGHT = Theme(
    window="#efefef", base="#ffffff", button="#f5f5f5", text="#191919", disabled="#a0a0a0",
    highlight="#1f6fc9", plot="#ffffff", ink="#666666", line="#257de0",
    idle="#666666", ok="#1a7f37", busy="#8a5c00",
    error_bg="#fdecea", error_text="#8a1c12", error_border="#b42318")
DARK = Theme(
    window="#262626", base="#353535", button="#454545", text="#efefef", disabled="#7a7a7a",
    highlight="#1f6fc9", plot="#191919", ink="#9c9c9c", line="#338ced",
    idle="#9c9c9c", ok="#3fb950", busy="#d29922",
    error_bg="#3d1a17", error_text="#ffb4aa", error_border="#b42318")


def palette(theme):
    # Derives the bevel shades from the button color, then sets the roles that matter.
    pal = QPalette(QColor(theme.button), QColor(theme.window))
    role = QPalette.ColorRole
    for r, color in (
            (role.WindowText, theme.text), (role.Text, theme.text), (role.ButtonText, theme.text),
            (role.Base, theme.base), (role.AlternateBase, theme.window),
            (role.ToolTipBase, theme.base), (role.ToolTipText, theme.text),
            (role.PlaceholderText, theme.disabled),
            (role.Highlight, theme.highlight), (role.HighlightedText, "#ffffff")):
        pal.setColor(r, QColor(color))
    for r in (role.WindowText, role.Text, role.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, r, QColor(theme.disabled))
    return pal


def tick_box_style(theme):
    """Tick boxes with an outline that shows on any background; Fusion's vanishes on dark."""
    check = (Path(__file__).parent / "check.svg").as_posix()
    rules = ("{0}::indicator{{width:12px;height:12px;border:1px solid %s;background:%s}}"
             "{0}::indicator:checked{{background:%s;border-color:%s;image:url(\"%s\")}}"
             % (theme.ink, theme.base, theme.highlight, theme.text, check))
    return rules.format("QTableView") + rules.format("QCheckBox")


def colored_button_style(theme, color):
    return (f"QPushButton:enabled{{background:{color};color:white}}"
            f"QPushButton:disabled{{background:{theme.button};color:{theme.disabled}}}")


def apply(app, choice) -> Theme:
    """Switch the application to ``choice`` (one of CHOICES) and return the colors in use."""
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):  # Qt 6.8+: also switches the window title bar
        hints.setColorScheme({LIGHT_NAME: Qt.ColorScheme.Light, DARK_NAME: Qt.ColorScheme.Dark}
                             .get(choice, Qt.ColorScheme.Unknown))
    dark = choice == DARK_NAME or (
        choice == SYSTEM and hints.colorScheme() == Qt.ColorScheme.Dark)
    theme = DARK if dark else LIGHT
    if app.style().name() != "fusion":
        app.setStyle("Fusion")  # native styles do not all honor a custom palette
    app.setPalette(palette(theme))
    return theme
