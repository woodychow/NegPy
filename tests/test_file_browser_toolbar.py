from types import SimpleNamespace

import pytest

from PyQt6 import sip
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QWidget

from negpy.desktop.view.styles.templates import BAR_BUTTON_HEIGHT, TOOLBAR_BUTTON_HEIGHT, BAR_TRACK_BUTTON_HEIGHT
from negpy.desktop.session import AssetListModel
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.sidebar.files import FileBrowser

from conftest import FakeController as _Controller, FakeRepo as _Repo


@pytest.fixture
def panel(qapp):
    controller = _Controller(_Repo())
    controller.session.asset_model = AssetListModel(controller.state)
    browser = FileBrowser(controller)
    browser.resize(300, 700)
    browser.show()
    browser.library_tree.resize(300, 400)
    browser.library_tree.show()
    qapp.processEvents()
    yield SimpleNamespace(file_browser=browser, library_tree=browser.library_tree)
    # Left to a garbage collection, the windows could go while the next test paints, which crashes Qt.
    for window in (browser.library_tree, browser.roll_row, browser):
        if not sip.isdeleted(window):
            sip.delete(window)


def test_each_section_toolbar_has_its_own_sort(panel):
    """The Film Strip's Sort orders the frames, the Library's the roll list. The strip's sits
    in the header, inside a track as tall as the header's other boxes."""
    browser = panel.file_browser
    tree = panel.library_tree

    assert browser.roll_row.isAncestorOf(browser.sort_btn)
    assert tree.isAncestorOf(tree.sort_btn)
    assert browser.sort_btn is not tree.sort_btn
    assert (browser.sort_btn.height(), tree.sort_btn.height()) == (BAR_TRACK_BUTTON_HEIGHT, TOOLBAR_BUTTON_HEIGHT)
    assert browser.search_input.height() == BAR_BUTTON_HEIGHT


def test_the_roll_row_buttons_are_icons_and_a_filter_on_takes_the_chip(panel):
    browser = panel.file_browser
    buttons = (browser.sort_btn, browser.sheet_btn, browser.roll_settings_btn, browser.apply_btn)
    assert all(btn.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly and not btn.text() for btn in buttons)

    browser._apply_sheet_filter("keepers", save=False)
    assert browser.sheet_btn.property("filtering") is True
    browser._apply_sheet_filter("all", save=False)
    assert browser.sheet_btn.property("filtering") is False


def test_the_strips_filter_button_is_lit_while_a_filter_hides_frames(panel, qapp):
    browser = panel.file_browser
    browser.session.state.uploaded_files = [{"name": "Frame_01.tif", "path": "/roll/Frame_01.tif", "hash": "1"}]
    told = []
    browser.filtering_changed.connect(told.append)

    browser._apply_sheet_filter("keepers", save=False)
    assert browser.filter_btn.property("filtering") is True
    browser._apply_sheet_filter("all", save=False)
    assert browser.filter_btn.property("filtering") is False

    browser.search_input.setText("Frame")
    QTest.qWait(400)
    assert browser.filter_btn.property("filtering") is True
    browser.clear_search()
    QTest.qWait(400)
    assert browser.filter_btn.property("filtering") is False
    assert told == [True, False, True, False]


def test_the_strips_filter_button_is_filled_while_its_row_is_open(panel):
    browser = panel.file_browser
    button = browser.filter_btn
    browser.set_filter_row_open(False)
    assert not button.isEnabled()  # nothing to filter yet
    browser.session.state.uploaded_files = [{"name": "Frame_01.tif", "path": "/roll/Frame_01.tif", "hash": "1"}]
    browser.set_filter_row_open(False)
    assert button.isEnabled()

    closed = button.grab().toImage()
    browser.set_filter_row_open(True)
    assert button.grab().toImage() != closed
    browser.set_filter_row_open(False)
    assert button.grab().toImage() == closed


def test_the_strips_filter_button_ends_where_the_drag_line_ends(panel):
    browser = panel.file_browser
    right = browser.filter_btn.mapTo(browser, browser.filter_btn.rect().topRight()).x() + 1
    assert browser.width() - right == 3 * THEME.space_md


def test_roll_settings_sits_before_apply_and_opens_its_dialog(panel, monkeypatch):
    browser = panel.file_browser
    layout = browser.roll_row.layout()
    opened = []
    monkeypatch.setattr(browser, "_build_roll_settings_dialog", lambda: opened.append(True) or None)

    browser.roll_settings_btn.click()

    assert layout.indexOf(browser.roll_settings_btn) + 1 == layout.indexOf(browser.apply_btn)
    assert opened == [True]


def test_the_roll_menu_holds_the_actions_out_of_view(panel):
    browser = panel.file_browser
    labels = [action.text() for action in browser.roll_menu_btn.menu().actions() if not action.isSeparator()]
    assert [label.split("\t")[0] for label in labels] == [
        "Add Files…",
        "Add Folder…",
        "Save to Folder Roll",
        "Save as Virtual Roll…",
        "Update Thumbnails",
        "Hot Folder",
        "Unload…",
        "Unload All…",
        "Reset Frames to Defaults…",
        "Restore Removed Frames…",
        "Film Strip Guide…",
    ]


def test_the_hot_folder_button_names_the_folder_it_watches(panel):
    browser = panel.file_browser
    files = browser.session.state.uploaded_files
    files[:] = [{"name": "a.tif", "path": "/scans/500T/a.tif", "hash": "h1"}, {"name": "b.tif", "path": "/scans/HP5/b.tif", "hash": "h2"}]
    browser.hot_folder_action.setChecked(True)
    assert "/scans/HP5" in browser.hot_folder_btn.toolTip(), "the newest frame's folder, the one the poll walks"
    files.clear()
    browser._update_tally()
    assert "Hot Folder is on and waits for a frame to load." in browser.hot_folder_btn.toolTip()
    assert browser.hot_folder_action.isEnabled(), "a Hot Folder that is on can always turn off"
    browser.hot_folder_action.setChecked(False)
    assert not browser.hot_folder_action.isEnabled()
    assert browser.hot_folder_action.toolTip().startswith("Load a frame first")
    files.append({"name": "a.tif", "path": "/scans/500T/a.tif", "hash": "h1"})
    browser._update_tally()
    assert browser.hot_folder_action.isEnabled()


def test_the_hot_folder_shows_in_the_row_while_it_is_on(panel):
    browser = panel.file_browser
    assert browser.hot_folder_btn.isHidden()

    browser.hot_folder_action.setChecked(True)
    assert not browser.hot_folder_btn.isHidden() and browser.scan_timer.isActive()

    browser.hot_folder_btn.click()
    assert not browser.hot_folder_action.isChecked()
    assert browser.hot_folder_btn.isHidden() and not browser.scan_timer.isActive()


@pytest.mark.parametrize("restored", [True, False])
def test_the_hot_folder_comes_back_only_with_a_restored_session(qapp, restored):
    """Hot Folder belongs to the saved session: a restore turns it back on, a fresh start forgets it."""
    repo = _Repo()
    controller = _Controller(repo)
    controller.session.asset_model = AssetListModel(controller.state)
    FileBrowser(controller).hot_folder_action.setChecked(True)

    controller = _Controller(repo)
    controller.session.asset_model = AssetListModel(controller.state)
    browser = FileBrowser(controller)
    browser.restore_hot_folder(restored)

    assert browser.hot_folder_action.isChecked() is restored
    assert browser.scan_timer.isActive() is restored
    assert repo.get_global_setting("session_hot_folder") is restored


def test_update_thumbnails_refreshes_the_whole_roll(panel):
    panel.file_browser.update_thumbnails_action.trigger()
    panel.file_browser.controller.request_thumbnail_refresh.assert_called_once_with("roll")


def test_update_thumbnails_cancels_instead_while_running(panel):
    panel.file_browser.controller.thumbnail_refresh_running = True

    panel.file_browser.update_thumbnails_action.trigger()

    panel.file_browser.controller.cancel_thumbnail_refresh.assert_called_once_with()
    panel.file_browser.controller.request_thumbnail_refresh.assert_not_called()


def test_update_thumbnails_reflects_the_running_state(panel):
    browser = panel.file_browser
    idle = browser.update_thumbnails_action.text()

    browser._on_thumbnail_refresh_state_changed(True)
    assert browser.update_thumbnails_action.text() == "Cancel Thumbnail Update"

    browser._on_thumbnail_refresh_state_changed(False)
    assert browser.update_thumbnails_action.text() == idle


def test_a_narrow_row_shows_the_save_button_as_its_icon_alone(panel, qapp):
    browser = panel.file_browser
    btn = browser.save_roll_btn
    row = browser.roll_row
    browser._show_save_roll(True)
    row.resize(1400, 40)
    row.show()
    qapp.processEvents()
    assert btn.isVisible() and btn.text()

    row.resize(400, 40)
    qapp.processEvents()
    assert btn.isVisible() and not btn.text()
    assert btn.toolTip()

    row.resize(1400, 40)
    qapp.processEvents()
    assert btn.isVisible() and btn.text()


def test_a_row_that_opens_narrow_keeps_room_to_type_in_the_filter_box(panel, qapp):
    """The save button's label goes first, then the roll's name, then the button; all come back with the room."""
    browser = panel.file_browser
    row, btn, title = browser.roll_row, browser.save_roll_btn, browser.roll_title
    browser.session.state.uploaded_files = [
        {"name": f"Frame_{i:02}.tif", "path": f"/roll/Frame_{i:02}.tif", "hash": str(i)} for i in range(12)
    ]
    browser._active_roll_name = lambda: ("", "A roll with a long name")
    browser._update_tally()

    # In a parent, as in the header: a window of its own would not go under the row's least width.
    header = QWidget()
    row.setParent(header)
    row.resize(320, 40)
    header.show()
    row.show()
    QTest.qWait(20)
    assert browser.search_input.width() >= 140
    assert btn.isHidden() and title.isHidden()

    seen = []
    for width in range(320, 1200, 20):
        row.resize(width, 40)
        QTest.qWait(1)
        qapp.processEvents()
        parts = (not btn.isHidden(), not title.isHidden(), bool(btn.text()))
        assert browser.search_input.width() >= 140, (width, parts)
        if not seen or seen[-1] != parts:
            seen.append(parts)
    assert [sum(parts[:2]) + (parts[2] and parts[0]) for parts in seen] == [0, 1, 2, 3]


def test_the_save_button_keeps_its_label_while_the_filter_box_keeps_a_usable_width(panel, qapp):
    browser = panel.file_browser
    row = browser.roll_row
    browser._show_save_roll(True)
    row.resize(1400, 40)
    row.show()
    qapp.processEvents()
    wide = browser.search_input.width()

    row.resize(1400 - (wide - 180), 40)
    qapp.processEvents()
    assert browser.search_input.width() == 180
    assert browser.save_roll_btn.text()


def test_frames_loaded_into_a_narrow_row_show_the_save_button(panel, qapp):
    """The button is shown and reaches its icon-only width outside the filter box's resize, so
    the row never ends with the button hidden or still at its label's width."""
    browser = panel.file_browser
    btn = browser.save_roll_btn
    row = browser.roll_row
    row.resize(400, 40)
    row.show()
    qapp.processEvents()

    browser._show_save_roll(True)
    qapp.processEvents()
    assert btn.isVisible() and not btn.text()

    row.resize(1400, 40)
    qapp.processEvents()
    assert btn.isVisible() and btn.text()


def test_a_label_change_while_icon_only_measures_the_new_label(panel, qapp):
    """The room check uses the width of the label the button would show, not an earlier one."""
    browser = panel.file_browser
    row = browser.roll_row
    browser._show_save_roll(True)
    row.resize(1400, 40)
    row.show()
    qapp.processEvents()
    widths = {}
    for to_folder in (False, True):
        browser._label_save_roll_button(to_folder)
        widths[to_folder] = browser.save_roll_btn.sizeHint().width()
    assert widths[False] != widths[True]

    row.resize(400, 40)
    qapp.processEvents()
    for to_folder in (False, True, False):
        browser._label_save_roll_button(to_folder)
        assert not browser.save_roll_btn.text()
        assert browser._save_named_width == widths[to_folder]
