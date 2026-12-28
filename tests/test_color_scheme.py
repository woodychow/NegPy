"""The saved color scheme is in place before any part of the interface reads a color."""

import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import pytest

from negpy.desktop.view.styles.theme import DEFAULT_SCHEME, SCHEMES, THEME, ThemeConfig, use_scheme


def test_every_scheme_changes_only_colors_the_theme_has():
    names = {f.name for f in fields(ThemeConfig) if f.type is str or f.type == "str"} | {"canvas_bg_default"}
    assert {name for tokens in SCHEMES.values() for name in tokens} <= names
    assert SCHEMES[DEFAULT_SCHEME] == {}, "the default scheme is the token file itself"


def test_a_scheme_changes_the_theme_in_place_and_back():
    try:
        use_scheme("gray")
        assert THEME.bg_panel == SCHEMES["gray"]["bg_panel"] != ThemeConfig.bg_panel
        use_scheme("a scheme that is gone")
        assert THEME == ThemeConfig()
    finally:
        use_scheme(DEFAULT_SCHEME)


@pytest.mark.parametrize("scheme, background", [("dark", "Charcoal"), ("gray", "Mid Gray")])
def test_the_canvas_starts_on_the_background_of_the_scheme_until_one_is_picked(scheme, background):
    from negpy.desktop.session import AppState
    from negpy.desktop.view.canvas.toolbar import CANVAS_COLORS

    try:
        use_scheme(scheme)
        assert CANVAS_COLORS[AppState().canvas_bg_index][2] == background
    finally:
        use_scheme(DEFAULT_SCHEME)


def test_a_picked_background_is_saved_where_every_version_can_read_it():
    """The scheme's own default saves no choice, and an index that older versions do not have has its own key."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from negpy.desktop.session import DesktopSessionManager

    session = SimpleNamespace(state=SimpleNamespace(canvas_bg_index=0), repo=MagicMock(), canvas_bg_changed=MagicMock())
    try:
        for scheme, index, saved, later in (("dark", 5, None, None), ("dark", 3, 3, None), ("gray", 5, None, 5), ("gray", 2, None, None)):
            use_scheme(scheme)
            session.state.canvas_bg_index = 0
            DesktopSessionManager.set_canvas_bg(session, index)
            session.repo.save_global_settings.assert_called_with({"canvas_bg_index": saved, "canvas_bg_later": later})
    finally:
        use_scheme(DEFAULT_SCHEME)


_START = """
import sys
from PyQt6.QtWidgets import QApplication
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import APP_CONFIG

repo = StorageRepository(APP_CONFIG.edits_db_path, APP_CONFIG.settings_db_path)
repo.initialize()
repo.save_global_setting("ui_color_scheme", "gray")
repo.save_global_setting("tutorial_seen", True)

def report(*_):
    from negpy.desktop.view.canvas import printing_notes
    from negpy.desktop.view.styles.theme import SCHEMES
    from negpy.desktop.view.widgets.collapsible import roll_revert_icon

    gray = SCHEMES["gray"]
    assert roll_revert_icon.__defaults__ == (gray["bg_card"],)
    assert printing_notes._CARD_BG.name() == gray["bg_input"].lower()
    assert gray["bg_panel"] in QApplication.instance().styleSheet()
    print("checked", flush=True)
    import os
    os._exit(0)

QApplication.exec = report
sys.argv = ["negpy"]
from negpy.desktop.main import main
main()
"""


def test_a_start_reads_the_saved_scheme_before_the_interface(tmp_path):
    run = subprocess.run(
        [sys.executable, "-c", _START],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=Path(__file__).parent.parent,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen", "NEGPY_USER_DIR": str(tmp_path), "ORT_DISABLE_TELEMETRY": "1"},
    )
    assert "checked" in run.stdout, run.stderr


@pytest.mark.parametrize("saved, shown", [({"canvas_bg_later": 5}, 5), ({"canvas_bg_index": 3, "canvas_bg_later": 5}, 3), ({}, None)])
def test_a_saved_background_comes_back(qapp, tmp_path, saved, shown):
    """An older version saves its pick beside a later color, and that pick is the newer one."""
    from negpy.desktop.session import DesktopSessionManager
    from negpy.infrastructure.storage.repository import StorageRepository

    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    repo.save_global_settings(saved)
    try:
        use_scheme("gray")
        assert DesktopSessionManager(repo).state.canvas_bg_index == (THEME.canvas_bg_default if shown is None else shown)
    finally:
        use_scheme(DEFAULT_SCHEME)
