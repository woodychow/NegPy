from PyQt6.QtCore import QRect, Qt
from PyQt6.QtGui import QColor, QPainter, QRegion
from PyQt6.QtWidgets import QSplitter, QSplitterHandle

from negpy.desktop.view.styles.templates import ink_on, with_alpha
from negpy.desktop.view.styles.theme import THEME

_LINE_INSET = 3 * THEME.space_md
# Below the handle, over an empty margin. A photo zoomed in reaches its upper edge.
_GRAB = THEME.space_md


class _StripHandle(QSplitterHandle):
    """A faint line that stops short of both ends, on the color of the photo and the strip."""

    def __init__(self, parent: "StripSplitter") -> None:
        super().__init__(Qt.Orientation.Vertical, parent)
        self._held = False

    def enterEvent(self, event) -> None:  # noqa: N802
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, a0) -> None:  # noqa: N802
        super().leaveEvent(a0)
        self.update()

    def mousePressEvent(self, a0) -> None:  # noqa: N802
        super().mousePressEvent(a0)
        self._held = True
        self.update()

    def mouseReleaseEvent(self, a0) -> None:  # noqa: N802
        super().mouseReleaseEvent(a0)
        self._held = False
        self.update()

    def line_color(self) -> QColor:
        ink = ink_on(THEME.text_secondary, self.splitter().ground)
        return with_alpha(ink, 70 if self._held or self.underMouse() else 16)

    def resizeEvent(self, a0) -> None:  # noqa: N802
        """Qt's own way to a grab area larger than the handle: a margin that takes the mouse and shows what is below."""
        grab = _GRAB if self.splitter().handleWidth() else 0
        self.setContentsMargins(0, 0, 0, grab)
        self.setAttribute(Qt.WidgetAttribute.WA_MouseNoMask, bool(grab))
        self.setMask(QRegion(self.contentsRect()))

    def paintEvent(self, a0) -> None:  # noqa: N802
        area = self.contentsRect()
        if area.isEmpty():
            return  # A folded strip has nothing to drag.
        p = QPainter(self)
        p.fillRect(area, QColor(self.splitter().ground))
        line = QRect(_LINE_INSET, area.top() + area.height() // 2, self.width() - 2 * _LINE_INSET, 1)
        if line.width() > 0:
            p.fillRect(line, self.line_color())


class StripSplitter(QSplitter):
    """The photo area above the Film Strip."""

    def __init__(self) -> None:
        super().__init__(Qt.Orientation.Vertical)
        self.ground = THEME.canvas_bg_black

    def createHandle(self) -> QSplitterHandle:  # noqa: N802
        return _StripHandle(self)

    def set_ground(self, ground: str) -> None:
        self.ground = ground
        for i in range(self.count()):
            self.handle(i).update()
