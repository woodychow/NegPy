"""A message that has to explain something must stay inside the canvas.

Most messages are a few words ("merging exposures"), but a failure has to say what went wrong
and what to do about it, so its pill grows for it instead of running off the canvas.
"""

from PyQt6.QtWidgets import QWidget

from tests.conftest import kept_window
from negpy.desktop.view.canvas.hud import CanvasHud

LONG = "Nikon High Efficiency (HE) raw — NegPy cannot decode this format. Re-shoot as Lossless Compressed, or convert to DNG."
SHORT = "merging exposures"


def _shown_hud(qapp, text, width):
    parent = kept_window(QWidget())
    parent.resize(width, 400)
    hud = CanvasHud(parent)
    hud.resize(width, hud.minimumHeight())
    hud.update_info("roll.nef · 4032 x 3024 px", "Color Negative")
    hud.showMessage(text, 5000)
    hud.layout().activate()
    return hud


def test_a_long_message_wraps_inside_the_canvas(qapp):
    hud = _shown_hud(qapp, LONG, 700)
    msg = hud.message
    hud.pill.layout().activate()
    assert hud.pill.parentWidget().rect().contains(hud.pill.geometry())
    assert hud.pill.rect().contains(msg.geometry())
    assert msg.heightForWidth(msg.width()) > msg.fontMetrics().lineSpacing(), "expected more than one line"
    assert msg.text() == LONG, "no text may be dropped"


def test_a_short_message_stays_on_one_line(qapp):
    hud = _shown_hud(qapp, SHORT, 1400)
    msg = hud.message
    assert msg.heightForWidth(msg.width()) <= msg.fontMetrics().lineSpacing() + 2
