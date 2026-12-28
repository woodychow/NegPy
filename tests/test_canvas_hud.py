import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QResizeEvent
from PyQt6.QtWidgets import QWidget

from tests.conftest import kept_window
from negpy.desktop.view.canvas.hud import CanvasHud, MessagePill
from negpy.desktop.view.styles.templates import TOP_ROW_HEIGHT
from negpy.desktop.view.styles.theme import THEME


def _hud(width=1200):
    """The parent is kept on the strip: a parentless strip that shows itself is a top-level window."""
    parent = kept_window(QWidget())
    hud = CanvasHud(parent)
    hud.resize(width, TOP_ROW_HEIGHT)
    return hud


_DUE_TIMER_AFTER_A_BACKGROUND_COLLECTION = """
import gc, threading, time
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget
from negpy.desktop.view.canvas.hud import CanvasHud

app = QApplication([])
gc.disable()

def strip():
    parent = QWidget()
    hud = CanvasHud(parent)
    hud.showMessage("x", 20)
    hud._keepalive = parent

strip()
thread = threading.Thread(target=gc.collect)
thread.start()
thread.join()
time.sleep(0.05)
QTest.qWait(30)
"""


_PAGES_DELETED_AFTER_A_COLLECTION = """
from PyQt6 import sip
from PyQt6.QtWidgets import QApplication, QStackedWidget, QWidget
from negpy.desktop.view.canvas.hud import CanvasHud

app = QApplication([])
window = QWidget()
pages = QStackedWidget(window)
pages.addWidget(QWidget())
hud = CanvasHud()
hud.set_pages(pages)
window.show()
# A collection clears the instance first and deletes the widgets after.
hud.__dict__.clear()
sip.delete(window)
"""


@pytest.mark.parametrize("script", [_DUE_TIMER_AFTER_A_BACKGROUND_COLLECTION, _PAGES_DELETED_AFTER_A_COLLECTION], ids=["timer", "pages"])
def test_a_collection_of_the_hud_ends_no_process(script):
    # In a subprocess: the failure is a segfault or an abort, which would end the test run.
    run = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=Path(__file__).parent.parent,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
    )
    assert run.returncode == 0, run.stderr


def test_update_info_fills_both_sides(qapp):
    hud = _hud()
    hud.update_info("roll.nef · 4032 x 3024 px", "C-41")
    assert hud.lbl_left.text() == "roll.nef · 4032 x 3024 px"
    assert hud.lbl_right.text() == "C-41"


def test_an_advisory_holds_the_message_slot_in_amber_between_messages(qapp):
    hud = _hud()
    hud.set_advisory("Gray preview")
    assert not hud.pill.isHidden() and hud.message.text() == "Gray preview"
    assert THEME.warn_amber in hud.message.styleSheet()
    hud.showMessage("Saved", 1000)
    assert hud.message.text() == "Saved"
    hud._expire_message()
    assert hud.message.text() == "Gray preview"
    hud.showMessage("Aborting…", -1)
    hud.set_advisory("Other warning")
    assert hud.message.text() == "Aborting…"
    hud.clear_message("Aborting…")
    assert hud.message.text() == "Other warning"
    hud.set_advisory("")
    assert hud.message.isHidden()


def test_show_message_keeps_case_and_arms_timer(qapp):
    """A path or a filename in a message must stay as written."""
    hud = _hud()
    hud.showMessage("Settings Copied")
    assert hud.message.text() == "Settings Copied"
    assert not hud.message.isHidden()
    assert not hud.pill.isHidden()
    assert hud._message_timer.interval() == 2500

    hud.showMessage("boom", timeout=1500)
    assert hud._message_timer.interval() == 1500


def test_an_expired_message_hides_an_otherwise_empty_pill(qapp):
    hud = _hud()
    hud.showMessage("Settings copied")
    hud._message_timer.timeout.emit()
    assert hud.message.isHidden()
    assert hud.pill.isHidden()


def test_set_progress_show_hide(qapp):
    hud = _hud()
    hud.set_progress(1, 4)
    assert hud.progress_visible()
    assert not hud.pill.isHidden()
    assert hud.message.text() == "1 / 4", "a job with no message says how far it is"

    hud.set_progress(0, 0)
    assert not hud.progress_visible()
    assert hud.pill.isHidden()

    hud.set_progress(2, 4)
    hud.hide_progress()
    assert not hud.progress_visible()


def _bar_pixels(done, total):
    """The bottom rows of a pill 400 px wide, clear of its rounded corners."""
    pill = MessagePill()
    pill.done, pill.total = done, total
    pill.setFixedSize(400, 36)
    image = pill.grab().toImage()
    y = image.height() - 3
    return [image.pixelColor(x, y).name() for x in range(image.width())]


def test_a_short_batch_paints_one_segment_per_item(qapp):
    row = _bar_pixels(1, 4)
    fill, track = QColor(THEME.progress_fill).name(), QColor(THEME.bg_well).name()
    assert row[20] == fill and row[150] == track and row[380] == track
    assert row[99] not in (fill, track), "a gap separates the segments"


def test_a_long_job_paints_one_continuous_bar(qapp):
    row = _bar_pixels(50, 100)
    fill, track = QColor(THEME.progress_fill).name(), QColor(THEME.bg_well).name()
    assert set(row[10:198]) == {fill}
    assert set(row[202:390]) == {track}


def test_zoom_note_survives_a_metadata_refresh(qapp):
    hud = _hud()
    hud.set_zoom_note("preview res · HQ off")
    hud.update_info("roll.nef", "C-41")
    assert hud.lbl_right.text() == "C-41 · preview res · HQ off"
    hud.showMessage("")
    hud.set_zoom_note("preview res")
    assert hud.lbl_right.text() == "C-41 · preview res" and hud.pill.isHidden()


def test_the_zoom_note_shows_with_no_frame_info(qapp):
    hud = _hud()
    hud.set_zoom_note("preview res")
    assert hud.lbl_right.text() == "preview res"
    hud.set_zoom_note("")
    assert hud.lbl_right.text() == ""


def _window(width=1200, height=700):
    """The strip over two pages, as the window stacks them, at rest with frame info on."""
    from PyQt6.QtWidgets import QStackedWidget, QVBoxLayout

    column = kept_window(QWidget())
    layout = QVBoxLayout(column)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    pages = QStackedWidget()
    for _ in range(2):
        pages.addWidget(QWidget())
    hud = CanvasHud()
    hud.setFixedHeight(TOP_ROW_HEIGHT)
    layout.addWidget(hud)
    layout.addWidget(pages, 1)
    hud.set_pages(pages)
    hud.update_info("roll.nef · 4032 x 3024 px", "Crystal Archive · Print Density 1.10")
    column.resize(width, height)
    column.show()
    layout.activate()
    hud.layout().activate()
    return hud, pages


_LONG = "Nikon High Efficiency (HE) raw cannot be decoded. Re-shoot as Lossless Compressed, or convert the file to DNG. " * 2


@pytest.mark.parametrize("info", [True, False])
def test_no_message_or_job_changes_the_size_of_the_picture(qapp, info):
    hud, pages = _window()
    if not info:
        hud.update_info("", "")
    hud.window().layout().activate()
    before = pages.size()
    for act in (
        lambda: hud.showMessage("Settings copied"),
        lambda: hud.showMessage(_LONG, kind="error"),
        lambda: hud.set_progress(3, 9),
        lambda: hud.set_abortable(True),
        lambda: hud.offer_undo("Reset Frames"),
        lambda: hud.set_advisory(_LONG),
    ):
        act()
        hud.window().layout().activate()
        assert not hud.pill.isHidden()
        assert pages.size() == before


def test_the_pill_sits_in_the_strip_and_over_the_picture_when_it_does_not_fit(qapp):
    hud, pages = _window()
    hud.showMessage("Exporting: a.tif (1/3)", -1)
    hud.layout().activate()
    pill = hud.pill
    assert pill.parentWidget() is hud and hud.rect().contains(pill.geometry())
    assert not pill.geometry().intersects(hud.lbl_left.geometry()) and not pill.geometry().intersects(hud.lbl_right.geometry())

    hud.showMessage(_LONG, 5000)
    assert pill.parentWidget() is pages.currentWidget() and not pill.isHidden()
    assert hud.message.text() == _LONG
    assert hud.message.wordWrap() and pages.currentWidget().rect().contains(pill.geometry())
    assert abs(pill.geometry().center().x() - pages.width() // 2) <= 1

    hud.showMessage("Exported", -1)
    assert pill.parentWidget() is hud and not pill.isHidden()


def test_a_message_or_a_job_moves_onto_the_photo_when_another_row_takes_the_header(qapp):
    hud, pages = _window()
    pill = hud.pill
    hud.showMessage("Exporting: a.tif (1/3)", -1)
    hud.set_abortable(True)
    assert pill.parentWidget() is hud

    hud.hide()
    assert pill.parentWidget() is pages.currentWidget() and pill.isVisible() and hud.abort_button.isVisible()
    hud.show()
    assert pill.parentWidget() is hud and pill.isVisible()


def test_a_note_for_the_header_alone_never_covers_the_photo(qapp):
    hud, _pages = _window()
    pill = hud.pill
    hud.set_busy("Processing…")
    assert pill.parentWidget() is hud and pill.isVisible()
    hud.hide()
    assert not pill.isVisible()
    hud.show()
    assert pill.isVisible()

    # Beside a job, whose Abort has to show, the note is no extra cover.
    hud.set_abortable(True)
    hud.hide()
    assert pill.isVisible()
    hud.set_abortable(False)
    assert not pill.isVisible()
    hud.showMessage("Settings copied")
    assert pill.isVisible()


@pytest.mark.parametrize("info", [True, False])
@pytest.mark.parametrize("width", [560, 860, 1200])
def test_abort_stays_in_place_while_a_job_names_its_frames(qapp, info, width):
    hud, _pages = _window(width)
    if not info:
        hud.update_info("", "")
    hud.set_abortable(True)
    places = set()
    for n, name in enumerate(("", "a.tif", "DSC_0001_final_v2.tif", "2026-12-28 " + "a_very_long_name" * 6 + ".tif", "b.tif"), start=1):
        hud.set_progress(n, 9)
        text = f"Exporting: {name} ({n}/9)" if name else "Exporting…"
        hud.showMessage(text, -1)
        hud.window().layout().activate()
        hud.layout().activate()
        hud.pill.layout().activate()
        places.add(_place(hud))
        if name:
            assert hud.message.text().endswith(f"({n}/9)"), "a cut name keeps the count"
        fits = hud.message.text() == text
        assert fits == (hud.pill.toolTip() == "")
    assert len(places) == 1


@pytest.mark.parametrize("info", [True, False])
def test_a_pill_that_fills_the_header_shows_whole(qapp, info):
    hud, _pages = _window()
    if not info:
        hud.update_info("", "")
    hud.set_abortable(True)
    seen = set()
    for width in range(300, 800, 11):
        hud.window().resize(width, 700)
        hud.showMessage("Exporting: DSC_0001_final_v2.tif (1/9)", -1)
        for part in (hud.window(), hud):
            part.layout().activate()
        seen.add(hud.pill.parentWidget())
        assert hud.pill.parentWidget().rect().contains(hud.pill.geometry()), width
    assert hud in seen


@pytest.mark.parametrize("info", [True, False])
@pytest.mark.parametrize("undo", ["", "Reset Frames", "Assign Capture Times"])
def test_a_second_click_on_abort_finds_no_other_target(qapp, info, undo):
    hud, _pages = _window()
    if not info:
        hud.update_info("", "")
    hud.set_abortable(True)
    if undo:
        hud.offer_undo(undo)
    for width in range(260, 900, 7):
        hud.window().resize(width, 700)
        places = []
        for text in ("Exporting…", "Exporting: DSC_0001_final_v2.tif (1/9)", "Aborting…"):
            hud.showMessage(text, -1)
            for part in (hud.window(), hud, hud.pill):
                part.layout().activate()
            places.append(_place(hud))
        hosts, across, down = zip(*places)
        assert len(set(hosts)) == len(set(down)) == 1 and max(across) - min(across) <= 1, (width, places)


def _place(hud):
    spot = hud.abort_button.mapTo(hud.window(), QPoint(0, 0))
    return hud.pill.parentWidget(), spot.x(), spot.y()


def test_the_pill_over_the_photo_stays_narrow_and_on_top(qapp):
    hud, pages = _window()
    page = pages.currentWidget()
    hud.showMessage(_LONG, 5000)
    assert hud.pill.parentWidget() is page and hud.pill.width() <= 640
    late = QWidget(page)
    late.setGeometry(page.rect())
    late.show()
    hud.showMessage(_LONG + "Again.", 5000)
    assert page.children().index(hud.pill) > page.children().index(late)


@pytest.mark.parametrize("room", [True, False])
def test_an_advisory_shows_whole_over_the_photo_and_cut_in_the_strip(qapp, room):
    hud, pages = _window(width=1200 if room else 280)
    hud.set_advisory(_LONG)
    if room:
        assert hud.pill.parentWidget() is hud and "…" in hud.message.text() and hud.pill.toolTip()
    else:
        assert hud.pill.parentWidget() is pages.currentWidget()
        assert hud.message.text() == _LONG and not hud.pill.toolTip()


def test_a_message_of_several_lines_shows_them_all(qapp):
    hud, pages = _window()
    text = "Validation Error\n\nCaused by:\n  In wgpuDeviceCreateTexture\n    Dimension X is over the limit"
    hud.showMessage(text, -1, kind="error")
    hud.pill.layout().activate()
    assert hud.pill.parentWidget() is pages.currentWidget()
    assert hud.message.height() >= 5 * hud.message.fontMetrics().lineSpacing()


def test_a_standing_warning_is_cut_in_a_narrow_strip_and_leaves_the_picture_alone(qapp):
    hud, _pages = _window(800)
    text = "Gray preview from the ILFORD GALERIE Smooth Pearl profile. Choose another profile or turn off Proof on Screen."
    hud.set_advisory(text)
    assert hud.pill.parentWidget() is hud
    assert "…" in hud.message.text() and text in hud.pill.toolTip()
    assert not hud.pill.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents), "the tooltip needs the mouse"


@pytest.mark.parametrize("job", [True, False])
def test_the_longer_side_takes_room_the_other_does_not_need(qapp, job):
    hud, _pages = _window(1200)
    if job:
        hud.showMessage("Exporting: a.tif (1/3)", -1)
        hud.set_abortable(True)
    for left, right in (("roll.nef", "Crystal Archive · Print Density 1.10 · " * 2), ("roll.nef · 4032 x 3024 px · " * 3, "Grade 2")):
        hud.update_info(left, right)
        hud.layout().activate()
        room = hud.lbl_left.width() + hud.lbl_right.width()
        assert hud.lbl_left.sizeHint().width() + hud.lbl_right.sizeHint().width() <= room, "the case needs both to fit"
        assert not hud.lbl_left.is_elided() and not hud.lbl_right.is_elided()


def test_a_floating_pill_follows_the_page_and_its_width(qapp):
    hud, pages = _window()
    hud.showMessage(_LONG, 5000)
    hud.window().layout().activate()
    pages.setCurrentIndex(1)
    assert hud.pill.parentWidget() is pages.widget(1) and not hud.pill.isHidden()

    hud.window().resize(420, 700)
    hud.window().layout().activate()
    qapp.sendEvent(pages, QResizeEvent(pages.size(), pages.size()))
    assert pages.widget(1).rect().contains(hud.pill.geometry())


def test_only_a_pill_with_a_button_takes_the_mouse_from_the_picture(qapp):
    hud, _pages = _window()
    through = Qt.WidgetAttribute.WA_TransparentForMouseEvents
    hud.showMessage("Settings copied")
    assert hud.pill.testAttribute(through)
    hud.set_abortable(True)
    assert not hud.pill.testAttribute(through)


def test_a_click_beside_abort_never_reaches_the_picture(qapp):
    from PyQt6.QtTest import QTest

    presses = []

    class Page(QWidget):
        def mousePressEvent(self, a0):
            presses.append(a0.position())

    hud, pages = _window(300)
    pages.setCurrentIndex(pages.addWidget(Page()))
    hud.showMessage("Exporting: a.tif (1/3)", -1)
    hud.set_abortable(True)
    pill = hud.pill
    assert pill.parentWidget() is pages.currentWidget()
    window = hud.window().windowHandle()
    for part in (pill, hud.abort_button):
        hud.abort_button.setEnabled(part is pill)
        spot = QPoint(4, pill.height() // 2) if part is pill else part.rect().center()
        QTest.mouseClick(window, Qt.MouseButton.LeftButton, pos=part.mapTo(hud.window(), spot))
        assert not presses
    QTest.mouseClick(window, Qt.MouseButton.LeftButton, pos=pages.mapTo(hud.window(), QPoint(20, 300)))
    assert len(presses) == 1


def test_show_message_kind_colours_the_message(qapp):
    """A failure and a progress note must not look the same."""
    hud = _hud()
    hud.showMessage("settings pasted")
    info_qss = hud.message.styleSheet()
    hud.showMessage("Could not write /tmp/x.tif", kind="error")
    assert hud.message.styleSheet() != info_qss
    assert THEME.error_text.upper() in hud.message.styleSheet().upper()


@pytest.mark.parametrize("which", ["undo", "abort"])
def test_a_double_click_on_a_button_ends_with_the_button(qapp, which):
    from PyQt6.QtTest import QTest

    clicks = []

    class Page(QWidget):
        def mousePressEvent(self, a0):
            clicks.append("photo")

        mouseDoubleClickEvent = mousePressEvent

        def mouseReleaseEvent(self, a0):
            clicks.append("let go")

    hud, pages = _window(300)
    hud.update_info("", "")
    pages.setCurrentIndex(pages.addWidget(Page()))
    hud.undo_requested.connect(lambda: clicks.append("undo"))
    hud.abort_requested.connect(lambda: clicks.append("abort"))
    hud.offer_undo("Reset Frames")
    hud.showMessage("Reset 12 frames to the defaults")
    if which == "abort":
        hud.set_abortable(True)
        hud.showMessage("Exporting: a.tif (1/3)", -1)
        hud.abort_requested.connect(lambda: hud.set_abortable(False))  # the job ends between the clicks
        hud.abort_requested.connect(lambda: hud.showMessage("Aborted"))
    hud.pill.layout().activate()
    assert hud.pill.parentWidget() is pages.currentWidget()
    button = hud.undo_button if which == "undo" else hud.abort_button
    window, spot = hud.window().windowHandle(), button.mapTo(hud.window(), button.rect().center())
    QTest.mouseDClick(window, Qt.MouseButton.LeftButton, pos=spot)
    assert clicks == [which]

    QTest.qWait(qapp.doubleClickInterval() + 50)
    hud.withdraw_undo()
    hud.showMessage("")
    QTest.mouseClick(window, Qt.MouseButton.LeftButton, pos=spot)
    assert clicks == [which, "photo", "let go"], "and a later click is the photo's"


def test_a_drag_that_ends_on_the_button_s_old_place_ends(qapp):
    from PyQt6.QtTest import QTest

    seen = []

    class Page(QWidget):
        def mousePressEvent(self, a0):
            seen.append("press")

        def mouseReleaseEvent(self, a0):
            seen.append("release")

    hud, pages = _window(300)
    hud.update_info("", "")
    pages.setCurrentIndex(pages.addWidget(Page()))
    hud.offer_undo("Reset Frames")
    hud.showMessage("Reset 12 frames to the defaults")
    hud.pill.layout().activate()
    window, spot = hud.window().windowHandle(), hud.undo_button.mapTo(hud.window(), hud.undo_button.rect().center())
    QTest.mouseClick(window, Qt.MouseButton.LeftButton, pos=spot)
    QTest.mousePress(window, Qt.MouseButton.LeftButton, pos=QPoint(spot.x(), 600))
    QTest.mouseRelease(window, Qt.MouseButton.LeftButton, pos=spot)
    assert seen == ["press", "release"]


def test_a_double_click_reaches_nothing_after_a_slow_undo(qapp):
    from time import sleep

    hud, _pages = _window(300)
    hud.offer_undo("Reset Frames")
    hud.undo_requested.connect(lambda: sleep(qapp.doubleClickInterval() / 1000 + 0.05))
    hud.undo_button.click()
    qapp.processEvents()
    assert hud._second_click._timer.isActive()


def test_abort_shows_only_for_an_abortable_job(qapp):
    hud = _hud()
    fired = []
    hud.abort_requested.connect(lambda: fired.append(True))
    hud.set_abortable(True)
    assert not hud.abort_button.isHidden()
    hud.abort_button.click()
    assert fired == [True]
    assert not hud.abort_button.isEnabled()
    assert hud.message.text() == "Aborting…"
    hud.set_abortable(False)
    assert hud.abort_button.isHidden()
    assert hud.message.isHidden()


def test_frame_position_follows_the_film_strip_order_and_filter(qapp):
    from negpy.desktop.session import AppState, AssetListModel
    from negpy.desktop.view.canvas.toolbar import frame_position

    state = AppState()
    state.uploaded_files = [
        {"name": "c.tif", "path": "/r/c.tif", "hash": "h3"},
        {"name": "a.tif", "path": "/r/a.tif", "hash": "h1"},
        {"name": "b.tif", "path": "/r/b.tif", "hash": "h2"},
    ]
    model = AssetListModel(state)

    assert frame_position(model, 1) == "1 / 3"
    model.set_sort_descending(True)
    assert frame_position(model, 1) == "3 / 3"
    model.set_filter("b", regex=False)
    assert frame_position(model, 1) == ""
    assert frame_position(model, 2) == ""


def _config(**meta):
    from dataclasses import replace

    from negpy.domain.models import ExportResolutionMode, WorkspaceConfig

    cfg = WorkspaceConfig()
    return replace(
        cfg,
        metadata=replace(cfg.metadata, **meta),
        export=replace(cfg.export, export_resolution_mode=ExportResolutionMode.PRINT, export_print_size=30.0, export_dpi=300),
    )


def test_info_off_shows_nothing():
    from negpy.desktop.view.canvas.hud import INFO_OFF, frame_info

    assert frame_info(INFO_OFF, _config(), "4032 x 3024 px", ["Paper"]) == ("", "")


def test_info_basic_is_size_and_the_brief_recipe():
    """The header names the frame and its place, so neither is in here."""
    from negpy.desktop.view.canvas.hud import INFO_BASIC, frame_info

    recipe = ["Crystal Archive", "Print Density 1.10", "Grade ISO-R 2"]
    assert frame_info(INFO_BASIC, _config(), "4032 x 3024 px", recipe, "Crystal") == (
        "4032 x 3024 px",
        "Crystal Archive · Print Density 1.10 · Grade ISO-R 2",
    )


def test_info_full_adds_gear_proof_and_export():
    from negpy.desktop.view.canvas.hud import INFO_FULL, frame_info

    cfg = _config(
        film="Portra 400", film_iso=400, push_pull=1, camera_make="Nikon", camera_model="Nikon F3", focal_length_mm=50.0, max_aperture=1.4
    )
    left, right = frame_info(INFO_FULL, cfg, "4032 x 3024 px", ["Crystal Archive", "Snap +0.20"], "Crystal")
    assert left == "4032 x 3024 px · Portra 400 @ EI 800 · Nikon F3 · 50mm f/1.4"
    assert right == "Crystal Archive · Snap +0.20 · Print 30 cm @ 300 dpi · Proof: Crystal"


def test_info_full_skips_empty_metadata_lines():
    from negpy.desktop.view.canvas.hud import INFO_FULL, frame_info

    assert frame_info(INFO_FULL, _config(), "", []) == ("", "Print 30 cm @ 300 dpi")


def test_a_negative_timeout_holds_the_message_until_cleared(qapp):
    hud = _hud()
    hud.showMessage("Exporting: a.tif (1/3)", -1)
    assert not hud._message_timer.isActive()
    hud.clear_message("Exporting: a.tif (1/3)")
    assert hud.message.isHidden()


def test_a_job_names_itself_again_after_a_message_that_passes(qapp):
    hud = _hud()
    hud.set_abortable(True)
    hud.showMessage("Auto-cropping frames…", -1)
    hud.showMessage("Could not write a.tif", 2500, "error")
    hud._message_timer.timeout.emit()
    assert hud.message.text() == "Auto-cropping frames…" and THEME.error_text not in hud.message.styleSheet()

    # The job ends under a message that passes.
    hud.showMessage("Settings copied", 1500)
    hud.set_abortable(False)
    hud.clear_message("Auto-cropping frames…")
    assert hud.message.text() == "Settings copied"
    hud._message_timer.timeout.emit()
    assert hud.message.isHidden()

    hud.showMessage("Exporting…", -1)
    hud.showMessage("Removing IR dust", 60000)
    hud.showMessage("")
    assert hud.message.text() == "Exporting…" and not hud._message_timer.isActive()
    hud.clear_message("Exporting…")
    assert hud.message.isHidden()


def test_clear_message_leaves_a_newer_message(qapp):
    hud = _hud()
    hud.showMessage("Processing…", -1)
    hud.showMessage("Export complete in 2.00s", 3000)
    hud.clear_message("Processing…")
    assert hud.message.text() == "Export complete in 2.00s"
    assert not hud.message.isHidden()


def test_no_text_or_job_asks_the_header_for_room(qapp):
    """The buttons beside it keep theirs, and a pill that finds too little floats."""
    hud, _pages = _window()
    hud.showMessage(_LONG)
    hud.set_progress(1, 4)
    assert (hud.minimumSizeHint().width(), hud.minimumSizeHint().height()) == (0, 0)


def test_a_bar_track_is_as_tall_as_a_bar_field():
    from negpy.desktop.view.styles.templates import BAR_BUTTON_HEIGHT, BAR_TRACK_BUTTON_HEIGHT, BAR_TRACK_PAD

    assert BAR_TRACK_BUTTON_HEIGHT + 2 * BAR_TRACK_PAD == BAR_BUTTON_HEIGHT


def test_undo_is_offered_beside_a_batch_message_and_withdrawn_on_click(qapp):
    hud = _hud()
    fired = []
    hud.undo_requested.connect(lambda: fired.append(True))

    hud.offer_undo("Reset Frames")
    assert hud.undo_button.isVisibleTo(hud.pill) and not hud.pill.isHidden()

    hud.undo_button.click()
    assert fired == [True]
    assert not hud.undo_button.isVisibleTo(hud.pill)


def test_undo_names_the_change_it_takes_back_beside_any_message(qapp):
    hud = _hud()
    hud.showMessage("Reset 12 frames to defaults", 2000)
    hud.offer_undo("Reset Frames")
    hud.showMessage("Settings copied", 2000)
    assert hud.message.text() == "Settings copied" and hud.undo_button.text() == "Undo Reset Frames"
    hud._message_timer.timeout.emit()
    assert hud.message.isHidden() and not hud.pill.isHidden() and hud.undo_button.text() == "Undo Reset Frames"
    assert hud._undo_timer.isActive() and hud._undo_timer.interval() == 8000
    hud._undo_timer.timeout.emit()
    assert hud.pill.isHidden()


@pytest.mark.parametrize("info", [True, False])
def test_an_error_shows_whole_while_a_job_runs(qapp, info):
    hud, _pages = _window()
    if not info:
        hud.update_info("", "")
    hud.set_progress(3, 36)
    hud.showMessage(_LONG, 5000, "error")
    assert hud.message.text() == _LONG and hud.message.wordWrap() and not hud.pill.toolTip()
    hud.showMessage("Exporting: " + _LONG, -1)
    assert "…" in hud.message.text() and hud.pill.toolTip(), "a job's own text is cut, so Abort stays in place"


_LONGEST_UNDO = "Apply Settings to Every Frame of the Roll"


@pytest.mark.parametrize("info", [True, False])
@pytest.mark.parametrize("width", [375, 600, 900, 1400])
def test_undo_beside_a_job_leaves_its_text_to_read(qapp, info, width):
    hud, _pages = _window(width)
    if not info:
        hud.update_info("", "")
    text = "Exporting: DSC_00012.tif (12/36)"
    hud.set_abortable(True)
    hud.set_progress(12, 36)
    hud.showMessage(text, -1)
    hud.offer_undo(_LONGEST_UNDO)
    hud.window().layout().activate()
    hud.pill.layout().activate()
    assert hud.message.text().endswith("(12/36)") and hud.message.width() >= min(160, hud.message.sizeHint().width())
    undo = hud.undo_button
    assert undo.width() >= undo.sizeHint().width()
    assert _LONGEST_UNDO in undo.text() + undo.toolTip()
    if width == 1400:
        assert hud.message.text() == text and _LONGEST_UNDO in undo.text()


@pytest.mark.parametrize("width", [270, 310])
@pytest.mark.parametrize("stays", [True, False])
def test_buttons_go_below_a_text_they_leave_no_room(qapp, width, stays):
    hud, pages = _window(width)
    hud.abort_button.setText("Abbrechen")
    text = "Rolle wird analysiert: DSC_0004_Hafen_Hamburg.ARW (4/36)"
    hud.set_abortable(True)
    hud.set_progress(4, 36)
    hud.showMessage(text, -1 if stays else 3000)
    hud.offer_undo(_LONGEST_UNDO)
    hud.window().layout().activate()
    hud.pill.layout().activate()
    message, pill = hud.message, hud.pill
    assert pill.parentWidget() is pages.currentWidget() and pill.parentWidget().rect().contains(pill.geometry())
    for button in (hud.abort_button, hud.undo_button):
        assert button.width() >= button.sizeHint().width() and button.y() > message.geometry().bottom()
        assert pill.rect().contains(button.geometry())
    assert message.width() >= 160 and message.text().replace("\u200b", "").endswith("(4/36)")
    assert message.height() >= message.heightForWidth(message.width())
    assert not stays or message.sizeHint().width() <= message.width(), "a cut text shows whole"

    hud.set_abortable(False)
    hud.hide_progress()
    hud.showMessage("OK")
    pill.layout().activate()
    assert hud.undo_button.x() > message.geometry().right(), "beside a short text again"

    hud.showMessage("")
    pill.layout().activate()
    assert hud.undo_button.width() >= hud.undo_button.sizeHint().width(), "a long name alone does not fit either"


def test_a_job_without_abort_keeps_one_width_too(qapp):
    hud, _pages = _window()
    widths = set()
    for n, name in enumerate(("a.tif", "DSC_0001_final_v2.tif"), start=1):
        hud.set_progress(n, 9)
        hud.showMessage(f"Reading: {name} ({n}/9)", -1)
        widths.add(hud.pill.width())
    assert len(widths) == 1


def test_a_name_longer_than_the_pill_wraps(qapp):
    hud, pages = _window()
    path = "/Volumes/Archive/" + "2026_12_28_a_very_long_name_with_no_space_" * 4 + ".tif"
    hud.showMessage("Could not write " + path, 5000, "error")
    message = hud.message
    assert message.text().replace("\u200b", "").endswith(path)
    hud.pill.layout().activate()
    words = re.split(r"[\s\u200b]+", message.text())
    assert max(message.fontMetrics().horizontalAdvance(w) for w in words) <= message.width()
    assert pages.currentWidget().rect().contains(hud.pill.geometry())


@pytest.mark.parametrize("scheme", ["dark", "gray"])
def test_every_message_color_reads_on_the_pill(scheme):
    from negpy.desktop.view.canvas.hud import _MESSAGE_COLORS
    from negpy.desktop.view.styles.templates import contrast
    from negpy.desktop.view.styles.theme import SCHEMES, ThemeConfig

    plate = SCHEMES[scheme].get("bg_message", ThemeConfig.bg_message)
    for color in (*_MESSAGE_COLORS.values(), THEME.text_primary, THEME.text_secondary):
        assert contrast(color, plate) >= 4.5


@pytest.mark.parametrize("scheme", ["dark", "gray"])
def test_the_job_bar_stands_out_from_its_track_and_the_pill(scheme):
    from negpy.desktop.view.styles.templates import contrast
    from negpy.desktop.view.styles.theme import SCHEMES, ThemeConfig

    for token in ("bg_well", "bg_message"):
        assert contrast(THEME.progress_fill, SCHEMES[scheme].get(token, getattr(ThemeConfig, token))) >= 3


def test_the_canvas_paints_each_background_in_its_own_color():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from negpy.desktop.view.canvas.toolbar import CANVAS_COLORS
    from negpy.desktop.view.canvas.widget import ImageCanvas

    canvas = SimpleNamespace(gpu_widget=MagicMock(), update=MagicMock())
    for color, rgb, _name in CANVAS_COLORS:
        ImageCanvas.set_background_color(canvas, *rgb)
        assert canvas._bg_color.name() == color.lower()


def test_frame_info_reads_on_every_canvas_background(qapp):
    from negpy.desktop.view.canvas.toolbar import CANVAS_COLORS
    from negpy.desktop.view.styles.templates import contrast

    def ink(label) -> str:
        return label.styleSheet().split("color: ")[1][:7]

    hud = _hud()
    for ground, *_ in CANVAS_COLORS:
        hud.set_ground(ground)
        for label in (hud.lbl_left, hud.lbl_right):
            assert contrast(ink(label), ground) >= 4.5, (ground, ink(label))


def test_text_that_already_reads_keeps_its_color():
    from negpy.desktop.view.styles.templates import ink_on

    assert ink_on(THEME.warn_amber, THEME.canvas_bg_black) == THEME.warn_amber


def test_text_is_light_up_to_mid_gray():
    from negpy.desktop.view.styles.templates import ink_on

    for ground in (THEME.canvas_bg_light_grey, THEME.canvas_bg_white):
        assert QColor(ink_on(THEME.text_secondary, ground)).lightnessF() < 0.45
    for ground in (THEME.canvas_bg_black, THEME.canvas_bg_dark_grey, THEME.canvas_bg_mid_grey):
        assert QColor(ink_on(THEME.text_secondary, ground)).lightnessF() > 0.7


def test_the_sides_show_their_whole_text_while_it_fits(qapp):
    hud = _hud(width=700)
    hud.update_info("6000 × 4000 px", "Digital (Adobe RGB) · Print Density 0.70 (auto) · Grade ISO-R 67 (auto)")
    hud.layout().activate()
    assert not hud.lbl_left.is_elided() and not hud.lbl_right.is_elided()
    hud.resize(300, hud.height())
    hud.grab()
    assert hud.lbl_right.is_elided()
