import math
import re
from negpy.kernel.system.i18n import tr
from typing import Any, List, Optional, Tuple

from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QTextLayout, QTextLine
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QLayout, QStackedWidget, QWidget

from negpy.desktop.view.styles.templates import BAR_BUTTON_HEIGHT, compact_button, ink_on, labeled_action, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.domain.models import ExportResolutionMode
from negpy.features.geometry.models import AspectRatio

_DEFAULT_MESSAGE_MS = 2500
# Long enough to read the batch message and reach the button.
_UNDO_OFFER_MS = 8000
_BAR_HEIGHT = 3
#: Up to this many items, the bar splits into one segment per item.
_MAX_SEGMENTS = 40
_SEGMENT_GAP = 2
_PILL_HEIGHT = BAR_BUTTON_HEIGHT
_PILL_WIDEST = 640
#: A job names one frame after the other, so its pill keeps one width and Abort stays in place.
_JOB_WIDTH = 380
#: The least room a cut text gets, enough for a count and a part of a name.
_LEAST_TEXT = 160
#: The most of the header's middle the pill takes beside frame info before it moves onto the picture.
_ROW_SHARE = 0.6

#: Over the picture, clear of its top edge.
_FLOAT_TOP = THEME.space_xl + THEME.space_lg

# Between two facts in the frame info: em spaces.
_GAP = "\u2003"
_ONE_LINE = 1e6
# Where a long path or file name may wrap.
_JOINTS = re.compile(r"(?<=\S)[/\\_.](?=\S)")
_NUMBER = re.compile(r"[+\-−]?\d[\d.,]*")

INFO_OFF, INFO_BASIC, INFO_FULL = range(3)
INFO_LEVEL_LABELS = (tr("Off"), tr("Basic"), tr("Full"))
_ABORTING = tr("Aborting…")
_UNDO_TIP = tr("Undo this change on every frame it reached.")
_MESSAGE_COLORS = {"warning": THEME.warn_amber, "error": THEME.error_text}


def _film_line(meta: Any) -> str:
    film = meta.film.strip()
    if film and meta.push_pull and meta.film_iso:
        return f"{film} @ EI {int(meta.film_iso * 2**meta.push_pull)}"
    return film or (f"ISO {meta.film_iso}" if meta.film_iso else "")


def _camera_line(meta: Any) -> str:
    make, model = meta.camera_make.strip(), meta.camera_model.strip()
    camera = model if make and model.lower().startswith(make.lower()) else " ".join(p for p in (make, model) if p)
    lens = meta.lens_model.strip()
    if not lens and meta.focal_length_mm:
        lens = f"{meta.focal_length_mm:g}mm" + (f" f/{meta.max_aperture:g}" if meta.max_aperture else "")
    return " · ".join(p for p in (camera, lens) if p)


def _export_line(export: Any) -> str:
    mode = export.export_resolution_mode
    if mode == ExportResolutionMode.PRINT:
        size = tr("Print {size:g} cm @ {dpi} dpi", size=export.export_print_size, dpi=export.export_dpi)
    elif mode == ExportResolutionMode.TARGET_PX:
        size = tr("Export {value} px", value=export.export_target_long_edge_px)
    else:
        size = ""
    paper = export.paper_aspect_ratio
    paper = tr("{ratio} paper", ratio=paper) if paper and paper not in (AspectRatio.ORIGINAL, AspectRatio.FREE) else ""
    return " · ".join(p for p in (size, paper) if p)


def frame_info(level: int, config: Any, res: str, recipe: List[str], proof: str = "") -> Tuple[str, str]:
    """Left and right text for an info level: the scan on the left, its print recipe on the right. The
    header itself names the frame. The caller passes the brief recipe at Basic and the whole one at Full."""
    if level == INFO_OFF:
        return "", ""
    if level == INFO_BASIC:
        return res, " · ".join(recipe)
    meta = config.metadata
    left = " · ".join(s for s in (res, _film_line(meta), _camera_line(meta)) if s)
    right = " · ".join(s for s in (*recipe, _export_line(config.export), tr("Proof: {value}", value=proof) if proof else "") if s)
    return left, right


class MessagePill(QWidget):
    """The latest message or job on a rounded plate: its text, Abort or Undo, and the job's progress
    along the bottom edge."""

    tip_as_written = True  # a message may name a file

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setSpacing(THEME.space_lg)
        self.message = QLabel()
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.hide()
        self.abort_button = labeled_action("", tr("Abort"), tr("Stop the running job."))
        self.undo_button = labeled_action("", tr("Undo"), _UNDO_TIP)
        self.undo_name = tr("Undo")
        for button in (self.abort_button, self.undo_button):
            compact_button(button)
            button.hide()
        layout.addWidget(self.message, 1)
        layout.addWidget(self.abort_button)
        layout.addWidget(self.undo_button)
        self._text = ""
        self.done = 0
        self.total = 0
        # A click beside a button stays here: the photo below would take it as a tool's click.
        self.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.hide()

    def set_text(self, text: str, color: str) -> None:
        self.message.setStyleSheet(
            f"color: {color}; font-size: {THEME.font_size_base}px; font-weight: {THEME.weight_semibold}; background: transparent;"
        )
        self._text = text
        self.message.setText(text)
        self.message.setVisible(bool(text))

    def shown_parts(self) -> list[QWidget]:
        return [part for part in (self.message, self.abort_button, self.undo_button) if not part.isHidden()]

    def fit(self, widest: int, elide: bool = False) -> bool:
        """Takes the size of its content, or the width of a job. Text that needs more wraps, because it
        may have to say why a file does not open and what to do; with ``elide`` it is cut. Buttons that
        leave the text too little room go below it. True if it takes one line with enough of the text to read."""
        self.message.setWordWrap(False)
        self.message.setText(self._text)
        layout = self.layout()
        assert isinstance(layout, QHBoxLayout)
        layout.setDirection(QHBoxLayout.Direction.LeftToRight)
        layout.setContentsMargins(THEME.space_xl, THEME.space_xs, THEME.space_xl, THEME.space_xs)
        text = self.message.sizeHint().width()
        job = self.total > 0 or not self.abort_button.isHidden()
        # The same for every text of a job, or Abort moves and a second click lands on Undo or on the photo.
        least = _LEAST_TEXT if job else min(text, _LEAST_TEXT)
        for whole in (True, False):
            self._name_undo(whole)
            hint = layout.totalSizeHint()
            beside = hint.width() - text
            tight = beside + least > widest
            if not tight:
                break
        below = tight and len(self.shown_parts()) > 1
        if below:
            layout.setDirection(QHBoxLayout.Direction.TopToBottom)
            hint, beside = layout.totalSizeHint(), 2 * THEME.space_xl
        job_width = _JOB_WIDTH + (0 if self.undo_button.isHidden() else layout.spacing() + self.undo_button.sizeHint().width())
        width = min(widest, job_width if job and (elide or hint.width() < job_width) else hint.width())
        cut = hint.width() > width and elide
        room = width - beside
        one_line = not below and "\n" not in self._text and (hint.width() <= width or (cut and room >= _LEAST_TEXT))
        if cut:
            self.message.setText(self.message.fontMetrics().elidedText(self._text, Qt.TextElideMode.ElideMiddle, room))
        elif not one_line:
            self.message.setWordWrap(True)
            self.message.setText(_JOINTS.sub("\\g<0>\u200b", self._text))
        if below or not (cut or one_line):
            layout.setContentsMargins(THEME.space_xl, THEME.space_md, THEME.space_xl, THEME.space_md)
            hint.setHeight(layout.totalHeightForWidth(width) if layout.hasHeightForWidth() else layout.totalSizeHint().height())
        self.setToolTip(wrap_tooltip(self._text) if cut else "")
        self.setFixedSize(width, max(hint.height(), _PILL_HEIGHT))
        # With nothing to click or to read, the photo below keeps the mouse.
        idle = self.abort_button.isHidden() and self.undo_button.isHidden() and not cut
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, idle)
        return one_line

    def _name_undo(self, whole: bool) -> None:
        """The change Undo takes back is on the button, or in its tooltip where the text needs the room."""
        self.undo_button.setText(self.undo_name if whole else tr("Undo"))
        self.undo_button.setToolTip(wrap_tooltip(_UNDO_TIP if whole else self.undo_name))

    def paintEvent(self, a0) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        plate = QPainterPath()
        plate.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), THEME.radius_xl, THEME.radius_xl)
        p.fillPath(plate, QColor(THEME.bg_message))
        p.setPen(QPen(QColor(THEME.border_primary), 1))
        p.drawPath(plate)
        if self.total:
            p.setClipPath(plate)
            self._paint_bar(p, self.height() - _BAR_HEIGHT)

    def _paint_bar(self, p: QPainter, top: int) -> None:
        track, fill = QColor(THEME.bg_well), QColor(THEME.progress_fill)
        if self.total > _MAX_SEGMENTS:
            p.fillRect(0, top, self.width(), _BAR_HEIGHT, track)
            p.fillRect(QRectF(0, top, self.width() * self.done / self.total, _BAR_HEIGHT), fill)
            return
        step = (self.width() + _SEGMENT_GAP) / self.total
        for i in range(self.total):
            p.fillRect(QRectF(i * step, top, step - _SEGMENT_GAP, _BAR_HEIGHT), fill if i < self.done else track)


class _InfoLabel(ElidedLabel):
    """Frame facts in one line: a gap in place of each " · ", and what *strong* matches in bold."""

    strong: re.Pattern | None = None

    def _line(self, text: str) -> QTextLayout:
        layout = QTextLayout(text, self.font())
        bold = []
        for match in self.strong.finditer(text) if self.strong else ():
            span = QTextLayout.FormatRange()
            span.start, span.length = match.start(), len(match.group())
            span.format.setFontWeight(THEME.weight_bold)
            bold.append(span)
        layout.setFormats(bold)
        layout.beginLayout()
        layout.createLine().setLineWidth(_ONE_LINE)
        layout.endLayout()
        return layout

    def _shown_text(self) -> str:
        return self.text().replace(" · ", _GAP)

    def _natural_width(self) -> int:
        if not self.text():
            return 0
        layout = self._line(self._shown_text())  # owns the line: Qt frees both together
        return math.ceil(layout.lineAt(0).naturalTextWidth())

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self._natural_width(), super().sizeHint().height())

    def is_elided(self) -> bool:
        return self._natural_width() > self.contentsRect().width()

    def paintEvent(self, a0) -> None:  # noqa: N802
        if not self.text():
            return
        rect, text = self.contentsRect(), self._shown_text()
        layout = self._line(text)
        if self.is_elided():
            room = rect.width() - self.fontMetrics().horizontalAdvance("…")
            cut = layout.lineAt(0).xToCursor(room, QTextLine.CursorPosition.CursorOnCharacter)
            layout = self._line(text[:cut].rstrip() + "…")
        line = layout.lineAt(0)
        right = bool(self.alignment() & Qt.AlignmentFlag.AlignRight)
        x = rect.right() + 1 - line.naturalTextWidth() if right else rect.left()
        layout.draw(QPainter(self), QPointF(x, rect.top() + (rect.height() - line.height()) / 2))


class _SecondClick(QObject):
    """Takes the rest of a double-click on a button of the pill. The first click changes the pill, so the
    second would land on the photo or on the other button."""

    _CLICK = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseButtonRelease)

    # On the class: a collection clears an instance's own while Qt still sends it events.
    _spot = QRect()
    _held = False

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._stop)

    def take(self, spot: QRect) -> None:
        self._spot, self._held = spot, False
        app = QApplication.instance()
        assert app is not None
        app.installEventFilter(self)
        self._timer.start(QApplication.doubleClickInterval())

    def _stop(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)

    def eventFilter(self, a0, a1) -> bool:  # noqa: N802
        if a1 is None or a1.type() not in self._CLICK:
            return False
        # A press and its release go the same way, or a drag on the photo never ends.
        taken = self._held
        if a1.type() == QEvent.Type.MouseButtonRelease:
            self._held = False
        else:
            taken = self._held = self._spot.contains(a1.globalPosition().toPoint())
        return taken


def _on_screen(widget: QWidget) -> QRect:
    return QRect(widget.mapToGlobal(QPoint(0, 0)), widget.size())


class CanvasHud(QWidget):
    """
    The middle of the header above the canvas: frame info, and messages and jobs in a pill. The
    pill floats over the page below while it does not fit here, so no message changes the size of
    the picture.
    """

    abort_requested = pyqtSignal()
    undo_requested = pyqtSignal()

    # On the class: a collection clears an instance's own before Qt stops sending it the pages' events.
    _pages: Optional[QStackedWidget] = None

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(THEME.space_lg, 0, THEME.space_lg, 0)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        layout.setSpacing(THEME.space_xl)

        self.lbl_left = _InfoLabel()
        self.lbl_right = _InfoLabel()
        self.lbl_right.strong = _NUMBER
        self.lbl_right.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_left.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.pill = MessagePill(self)
        self.message = self.pill.message
        self.abort_button = self.pill.abort_button
        self.abort_button.clicked.connect(self._on_abort)
        self.undo_button = self.pill.undo_button
        self.undo_button.clicked.connect(self._on_undo)
        self._second_click = _SecondClick(self)
        self._undo_timer = QTimer(self)
        self._undo_timer.setSingleShot(True)
        self._undo_timer.timeout.connect(self.withdraw_undo)

        layout.addWidget(self.lbl_left, 1)
        layout.addWidget(self.pill)
        layout.addWidget(self.lbl_right, 1)

        self._info = ("", "")
        self._zoom_note = ""
        self._advisory = ""
        self._busy = ""
        self._text, self._kind = "", "info"
        self._standing = ("", "info")

        self._message_timer = QTimer(self)
        self._message_timer.setSingleShot(True)
        # A bound method, not a lambda: a collection on another thread clears a closure and defers the
        # widget's delete, so a due timer would call a function with no closure.
        self._message_timer.timeout.connect(self._expire_message)
        self._progress_timer = QTimer(self)
        self._progress_timer.setSingleShot(True)
        self._progress_timer.timeout.connect(self.hide_progress)
        self.set_ground(THEME.bg_panel)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """None: the header's controls keep their room, and a message that finds too little floats."""
        return QSize(0, 0)

    def set_pages(self, pages: QStackedWidget) -> None:
        """The pages below the strip; the pill floats over the one that shows."""
        self._pages = pages
        pages.installEventFilter(self)
        pages.currentChanged.connect(self._place_pill)
        self._place_pill()

    def set_ground(self, ground: str) -> None:
        """The canvas background, which the header fills with and this text reads against."""
        qss = f"color: {ink_on(THEME.text_secondary, ground)}; font-size: {THEME.font_size_base}px; background: transparent;"
        for label in (self.lbl_left, self.lbl_right):
            label.setStyleSheet(qss)
        self._sync()

    def progress_visible(self) -> bool:
        return self.pill.total > 0

    def update_info(self, left: str, right: str) -> None:
        self._info = (left, right)
        self._sync()

    def set_advisory(self, text: str) -> None:
        """A standing warning about the whole preview, in the message slot whenever no message shows."""
        self._advisory = text
        self._sync()

    def set_busy(self, text: str) -> None:
        """What goes on until it is set to "". It shows while no message does, and never over the photo without a button or a job."""
        if text != self._busy:
            self._busy = text
            self._sync()

    def set_zoom_note(self, note: str) -> None:
        """Qualifier for what the canvas shows at this zoom."""
        self._zoom_note = note
        self._sync()

    def showMessage(self, text: str, timeout: int = 0, kind: str = "info") -> None:
        """kind: "info" | "warning" | "error". A negative timeout keeps the message until
        clear_message, and it comes back after one that passes; an empty text ends one that passes.
        Without room in the header a message moves onto the photo."""
        self._message_timer.stop()
        if timeout < 0:
            self._standing = (text, kind)
        elif text:
            self._message_timer.start(timeout or _DEFAULT_MESSAGE_MS)
        else:
            text, kind = self._standing
        self._text, self._kind = text, kind
        self._sync()

    def _expire_message(self) -> None:
        self.showMessage("")

    def clear_message(self, text: str) -> None:
        """Clears the message only if it is still `text`, so a later message survives."""
        if text and self._standing[0] == text:
            self._standing = ("", "info")
        if text and self._text == text:
            self.showMessage("")

    def offer_undo(self, label: str) -> None:
        """Undo for the change to several frames that *label* names. The button names it too, because
        any message may stand beside it."""
        self.pill.undo_name = tr("Undo {label}", label=label)
        self.undo_button.show()
        self._undo_timer.start(_UNDO_OFFER_MS)
        self._sync()

    def withdraw_undo(self) -> None:
        self._undo_timer.stop()
        self.undo_button.hide()
        self._sync()

    def _on_undo(self) -> None:
        spot = _on_screen(self.undo_button)
        self.withdraw_undo()
        self.undo_requested.emit()
        # Last, because Undo over many frames holds the window for longer than a double-click.
        self._second_click.take(spot)

    def set_abortable(self, on: bool) -> None:
        self.abort_button.setEnabled(True)
        self.abort_button.setVisible(on)
        if not on:
            self.clear_message(_ABORTING)
        self._sync()

    def _on_abort(self) -> None:
        spot = _on_screen(self.abort_button)
        # A job stops at its next item, so the pill says so until the batch ends.
        self.abort_button.setEnabled(False)
        self.showMessage(_ABORTING, -1)
        self.abort_requested.emit()
        self._second_click.take(spot)

    def set_progress(self, current: int, total: int) -> None:
        if total <= 0:
            self.hide_progress()
            return
        self._progress_timer.stop()
        self.pill.done, self.pill.total = max(0, min(current, total)), total
        if current >= total:
            self._progress_timer.start(1000)
        self._sync()

    def hide_progress(self) -> None:
        self._progress_timer.stop()
        self.pill.done = self.pill.total = 0
        self._sync()

    def _pill_text(self) -> Tuple[str, str]:
        """What the pill says, and its color."""
        if self._text:
            return self._text, _MESSAGE_COLORS.get(self._kind, THEME.text_primary)
        if self._busy:
            return self._busy, THEME.text_primary
        if self._advisory:
            return self._advisory, THEME.warn_amber
        # A job that names no item still says how far it is.
        return (f"{self.pill.done} / {self.pill.total}" if self.pill.total else ""), THEME.text_secondary

    def _sync(self) -> None:
        left, right = self._info
        self.lbl_left.setText(left)
        self.lbl_left.setToolTip(left)
        self.lbl_right.setText(" · ".join(s for s in (right, self._zoom_note) if s))
        self.pill.set_text(*self._pill_text())
        self._place_pill()
        self.update()

    def _place_pill(self, *_args) -> None:
        pill, layout = self.pill, self.layout()
        assert isinstance(layout, QHBoxLayout)
        page = self._pages.currentWidget() if self._pages is not None else self.parentWidget()
        if page is None or not pill.shown_parts():
            pill.hide()
            self._share_room()
            return
        # A message that passes shows whole. What stays until it is cleared may be cut: its tooltip has the rest.
        stays = not self._message_timer.isActive()
        room = max(1, int(self.width() * _ROW_SHARE) if any(self._info) else self.width() - 2 * (THEME.space_lg + layout.spacing()))
        in_strip = not self.isHidden() and pill.fit(room, elide=stays)
        host = self if in_strip else page
        if not in_strip and self._busy and not self._text and not pill.total and not self._pill_buttons_shown():
            pill.hide()
            self._share_room()
            return
        if pill.parentWidget() is not host:
            layout.removeWidget(pill)
            pill.setParent(host)
            if in_strip:
                layout.insertWidget(1, pill)
        if not in_strip:
            room = (self._pages or page).width()
            pill.fit(max(1, min(_PILL_WIDEST, room - 2 * THEME.space_2xl)), elide=stays and (bool(self._text) or not self._advisory))
            pill.move((room - pill.width()) // 2, _FLOAT_TOP)
        pill.show()
        pill.raise_()
        pill.update()
        self._share_room()

    def _pill_buttons_shown(self) -> bool:
        return not (self.abort_button.isHidden() and self.undo_button.isHidden())

    def event(self, a0) -> bool:
        done = super().event(a0)
        if a0 is not None and a0.type() in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent):
            self._place_pill()
        return done

    def _share_room(self) -> None:
        """Half the room for each side's text, or more for the longer one while the other has some to spare."""
        layout = self.layout()
        assert isinstance(layout, QHBoxLayout)
        taken = self.pill.width() + layout.spacing() if self.pill.parentWidget() is self and not self.pill.isHidden() else 0
        room = self.width() - 2 * THEME.space_lg - layout.spacing() - taken
        left, right = (label.sizeHint().width() for label in (self.lbl_left, self.lbl_right))
        if max(left, right) <= room // 2 or left + right > room:
            left = right = 1
        elif left > right:
            right = room - left
        else:
            left = room - right
        layout.setStretchFactor(self.lbl_left, left)
        layout.setStretchFactor(self.lbl_right, right)

    def eventFilter(self, a0, a1) -> bool:  # noqa: N802
        if a0 is self._pages and a1 is not None and a1.type() == QEvent.Type.Resize:
            self._place_pill()
        return super().eventFilter(a0, a1)

    def resizeEvent(self, a0) -> None:  # noqa: N802
        super().resizeEvent(a0)
        self._place_pill()
