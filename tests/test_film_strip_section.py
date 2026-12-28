from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QWidget

from negpy.desktop.view import main_window
from negpy.desktop.view.main_window import MainWindow
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.strip_splitter import StripSplitter


@pytest.fixture
def win(qapp):
    splitter = StripSplitter()
    strip = QWidget()
    strip.light_table_view = QWidget()
    toolbar = MagicMock()
    toolbar.isAncestorOf.return_value = False
    toolbar.mode.return_value = "photo"
    toolbar.roll_row_shown.side_effect = lambda: toolbar.mode() == "roll"
    toolbar.set_mode.side_effect = lambda mode: setattr(toolbar.mode, "return_value", mode)
    splitter.addWidget(QWidget())
    splitter.addWidget(strip)
    splitter.resize(400, 800)
    splitter.show()
    splitter.setSizes([500, 300])
    qapp.processEvents()
    win = SimpleNamespace(
        file_browser=strip,
        strip_splitter=splitter,
        toolbar=toolbar,
        canvas=MagicMock(),
        focusWidget=splitter.focusWidget,
        _strip_open_height=300,
        _strip_opened_for_search=False,
        light_table_active=lambda: False,
        controller=MagicMock(),
        state=SimpleNamespace(canvas_bg_index=0),
    )
    for name in (
        "film_strip_expanded",
        "set_film_strip_expanded",
        "focus_search",
        "open_roll_row",
        "close_roll_row",
        "focus_frames",
        "_set_shown",
    ):
        setattr(win, name, getattr(MainWindow, name).__get__(win))
    yield win
    splitter.hide()


def test_a_hidden_strip_leaves_the_canvas_the_whole_height(win, qapp):
    before = win.strip_splitter.sizes()

    MainWindow.toggle_film_strip(win)
    qapp.processEvents()
    assert win.strip_splitter.widget(0).height() == win.strip_splitter.height()
    assert win.file_browser.isHidden()
    win.controller.session.repo.save_global_setting.assert_called_with("section_expanded_frames", False)

    MainWindow.toggle_film_strip(win)
    qapp.processEvents()
    assert win.strip_splitter.sizes() == before
    assert not win.file_browser.isHidden()


def _shown(handle):
    return handle.grab(handle.contentsRect()).toImage()


def test_everything_around_the_photo_takes_the_canvas_background(win):
    from negpy.desktop.view.canvas.toolbar import CANVAS_COLORS

    win.empty_state, win.file_browser.set_ground, win.reference_pane = MagicMock(), MagicMock(), MagicMock()
    for index, (color, _rgb, _name) in enumerate(CANVAS_COLORS):
        win.state.canvas_bg_index = index
        MainWindow._sync_canvas_ground(win)
        for part in (win.canvas.hud, win.empty_state, win.toolbar, win.file_browser):
            part.set_ground.assert_called_with(color)
        assert win.strip_splitter.ground == color
        assert win.reference_pane.update.call_count == index + 1, "it paints the color, and nothing else repaints it"
        assert _shown(win.strip_splitter.handle(1)).pixelColor(1, 0).name() == QColor(color).name()


def test_the_drag_line_is_faint_stops_short_of_both_ends_and_brightens_in_the_hand(win):
    splitter = win.strip_splitter
    for color in (THEME.canvas_bg_charcoal, THEME.canvas_bg_white):
        splitter.set_ground(color)
        handle = splitter.handle(1)

        def line() -> list[int]:
            """How far each pixel of the middle row is from the background."""
            image = _shown(handle)
            y = image.height() // 2
            return [abs(image.pixelColor(x, y).green() - QColor(color).green()) for x in range(image.width())]

        rest = line()
        assert rest[0] == rest[8] == rest[-1] == rest[-9] == 0
        assert 0 < rest[len(rest) // 2] < 20
        QTest.mousePress(handle, Qt.MouseButton.LeftButton)
        held = line()
        QTest.mouseRelease(handle, Qt.MouseButton.LeftButton)
        handle.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, True)
        assert line() == held, "it brightens under the mouse too"
        handle.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
        assert held[len(held) // 2] > 2 * rest[len(rest) // 2]


def test_the_drag_line_is_easy_to_grab_and_gone_with_the_strip(win, qapp):
    splitter = win.strip_splitter
    handle = splitter.handle(1)
    assert handle.height() >= splitter.handleWidth() + THEME.space_md
    assert handle.y() == splitter.sizes()[0], "a photo zoomed in keeps the clicks at its lower edge"
    below = handle.y() + splitter.handleWidth() + THEME.space_md - 1
    assert splitter.childAt(200, handle.y()) is splitter.childAt(200, below) is handle
    assert splitter.childAt(200, handle.y() - 1) is not handle
    # The margin that widens the grab area shows what is below it.
    assert handle.mask().boundingRect() == handle.contentsRect()

    win.set_film_strip_expanded(False)
    qapp.processEvents()
    assert handle.isHidden()


def test_only_an_open_strip_saves_its_height(win):
    win.set_film_strip_expanded(False)
    save = win.controller.session.repo.save_global_setting
    save.reset_mock()
    MainWindow._on_strip_splitter_moved(win)
    save.assert_not_called()

    win.set_film_strip_expanded(True)
    save.reset_mock()
    MainWindow._on_strip_splitter_moved(win)
    save.assert_called_once_with("film_strip_height", win.strip_splitter.sizes()[1])


@pytest.mark.parametrize(
    "saved, height",
    [
        ({}, 247),
        # An older build saved the strip with the toolbar below it.
        ({"film_strip_splitter_sizes": [600, 353]}, 300),
        ({"film_strip_splitter_sizes": [600, 353], "film_strip_height": 210}, 210),
        ({"film_strip_splitter_sizes": "broken"}, 247),
    ],
)
def test_the_strip_keeps_the_height_an_older_build_saved(saved, height):
    repo = MagicMock()
    repo.get_global_setting.side_effect = lambda key, default=None: saved.get(key, default)
    assert main_window._saved_strip_height(repo) == height


def test_the_filter_key_opens_the_roll_row_and_the_strip(win):
    win.file_browser.focus_search = MagicMock()
    win.set_film_strip_expanded(False)

    MainWindow.focus_search(win)

    win.toolbar.set_mode.assert_called_once_with("roll")
    assert win.film_strip_expanded()
    win.file_browser.focus_search.assert_called_once()


@pytest.mark.parametrize("group, has_rolls, opens_rolls", [("library", True, True), ("library", False, False), ("roll", True, False)])
def test_the_filter_key_opens_the_roll_filter_on_the_library_tab(win, group, has_rolls, opens_rolls):
    win.file_browser.focus_search = MagicMock()
    win.drawer = SimpleNamespace(isVisible=lambda: True)
    tree = SimpleNamespace(focus_filter_bar=MagicMock(return_value=has_rolls))
    win.right_panel = SimpleNamespace(active_group_key=lambda: group, library_tree=tree)

    MainWindow.focus_search(win)

    assert tree.focus_filter_bar.called is (group == "library")
    assert win.file_browser.focus_search.called is not opens_rolls


def test_the_filter_button_opens_the_header_row_with_the_library_tab_open(win):
    win.file_browser.focus_search = MagicMock()
    win.drawer = SimpleNamespace(isVisible=lambda: True)
    tree = SimpleNamespace(focus_filter_bar=MagicMock(return_value=True))
    win.right_panel = SimpleNamespace(active_group_key=lambda: "library", library_tree=tree)

    MainWindow.toggle_roll_row(win)

    assert win.toolbar.mode() == "roll"
    win.file_browser.focus_search.assert_called_once()
    tree.focus_filter_bar.assert_not_called()


@pytest.mark.parametrize("on_table", [True, False])
def test_the_filter_key_searches_frames_from_the_light_table(win, monkeypatch, on_table):
    win.file_browser.focus_search = MagicMock()
    win.drawer = SimpleNamespace(isVisible=lambda: True)
    tree = SimpleNamespace(focus_filter_bar=MagicMock(return_value=True))
    win.right_panel = SimpleNamespace(active_group_key=lambda: "library", library_tree=tree)
    focused = win.file_browser.light_table_view if on_table else QWidget()
    monkeypatch.setattr(main_window.QApplication, "focusWidget", lambda: focused)

    MainWindow.focus_search(win)

    assert win.file_browser.focus_search.called is on_table
    assert tree.focus_filter_bar.called is not on_table


@pytest.mark.parametrize("was_open", [True, False])
def test_leaving_the_search_puts_the_strip_back(win, was_open):
    win.set_film_strip_expanded(was_open)
    win.file_browser.focus_search = win.file_browser.clear_search = MagicMock()
    MainWindow.focus_search(win)
    # A second press finds the strip open already, and must not forget who opened it.
    MainWindow.focus_search(win)

    MainWindow.leave_search(win)

    assert win.film_strip_expanded() is was_open
    assert win.toolbar.mode() == "photo"
    assert win.file_browser.clear_search.call_count == 3


def test_leaving_the_search_keeps_a_strip_opened_by_hand(win):
    win.set_film_strip_expanded(False)
    win.file_browser.focus_search = win.file_browser.clear_search = MagicMock()
    MainWindow.focus_search(win)
    MainWindow.toggle_film_strip(win)
    MainWindow.toggle_film_strip(win)

    MainWindow.leave_search(win)

    assert win.film_strip_expanded()


def test_a_search_in_the_light_table_leaves_the_strip_alone(win):
    win.set_film_strip_expanded(False, persist=False)
    win.light_table_active = lambda: True
    win.file_browser.focus_search = win.file_browser.clear_search = MagicMock()
    save = win.controller.session.repo.save_global_setting
    save.reset_mock()

    MainWindow.focus_search(win)
    assert win.toolbar.mode() == "roll"
    assert not win.film_strip_expanded()
    MainWindow.leave_search(win)

    assert not win.film_strip_expanded()
    save.assert_not_called()


def test_the_filter_button_closes_the_row_and_keeps_the_filter_and_the_strip(win):
    win.set_film_strip_expanded(False)
    win.file_browser.focus_search, win.file_browser.clear_search = MagicMock(), MagicMock()

    MainWindow.toggle_roll_row(win)
    assert win.toolbar.mode() == "roll"
    win.file_browser.focus_search.assert_called_once()

    MainWindow.toggle_roll_row(win)
    assert win.toolbar.mode() == "photo"
    win.file_browser.clear_search.assert_not_called()

    # The strip counts as opened by hand from here, so a later search leaves it open.
    MainWindow.focus_search(win)
    MainWindow.leave_search(win)
    assert win.film_strip_expanded()


@pytest.mark.parametrize("found", [0, 3])
def test_leaving_the_search_keeps_the_strip_that_holds_library_results(win, found):
    win.set_film_strip_expanded(False)
    win.file_browser.focus_search = win.file_browser.clear_search = MagicMock()
    MainWindow.focus_search(win)
    MainWindow._keep_search_open(win, found)

    MainWindow.leave_search(win)

    assert win.film_strip_expanded() is bool(found)
