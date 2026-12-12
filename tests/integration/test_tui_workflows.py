"""Level 2 — Integration tests: TUI workflows.

Validate terminal UI interactions with mocked backend.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import ratatui as r

from tui import main as app


def key(code, ch=0, mods=0):
    return SimpleNamespace(kind="key", code=code, ch=ch, mods=mods)


def text(value):
    return [key(r.KeyCode.Char, ord(c)) for c in value]


ENTER = key(r.KeyCode.Enter)
ESC = key(r.KeyCode.Esc)
QUIT = key(r.KeyCode.Char, ord("q"))


@pytest.fixture
def terminal(monkeypatch, tmp_path):
    term = MagicMock()
    term.draw_paragraph.return_value = True
    monkeypatch.setattr(app.r, "Terminal", lambda: term)
    paragraph = MagicMock()
    monkeypatch.setattr(app.r.Paragraph, "from_text", lambda value: paragraph)
    monkeypatch.setenv("GOALPOST_LOG_DIR", str(tmp_path / "logs"))
    return term


@pytest.mark.parametrize("index", range(5))
def test_every_menu_option_can_return_and_exit(terminal, index):
    events = [key(r.KeyCode.Down)] * index + [ENTER]
    if index < 3:
        events += [None, SimpleNamespace(kind="resize"), ESC, QUIT]
    elif index == 3:
        events += [None, ENTER, QUIT]
    terminal.next_event_typed.side_effect = events
    app.run_tui()
    terminal.disable_raw.assert_called_once_with()
    terminal.show_cursor.assert_called_once_with()
    terminal.leave_alt.assert_called_once_with()
    terminal.close.assert_called_once_with()


def test_prompt_uses_events_not_input(terminal, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("raw-mode input()"))
    terminal.next_event_typed.side_effect = (
        [None]
        + text("squadx")
        + [
            key(r.KeyCode.Backspace),
            ENTER,
            ENTER,
        ]
    )
    assert app._run_prompt_flow(terminal, "Test", ["Path", "Optional"]) == {
        "Path": "squad",
        "Optional": "",
    }


def test_ctrl_c_restores_terminal(terminal):
    terminal.next_event_typed.side_effect = [ENTER, key(r.KeyCode.Char, ord("c"), r.KeyMods.CTRL)]
    app.run_tui()
    terminal.disable_raw.assert_called_once()
    terminal.close.assert_called_once()


def test_fatal_error_restores_terminal_and_reports_log(terminal, tmp_path, capsys):
    terminal.next_event_typed.side_effect = RuntimeError("event failure")
    with pytest.raises(SystemExit) as error:
        app.run_tui()
    assert error.value.code == 1
    assert str(tmp_path / "logs/tui.log") in capsys.readouterr().err
    terminal.disable_raw.assert_called_once()
    terminal.close.assert_called_once()


def test_cleanup_attempts_all_steps_even_if_one_fails(terminal):
    terminal.next_event_typed.side_effect = [QUIT]
    terminal.disable_raw.side_effect = RuntimeError("cleanup failed")
    with pytest.raises(SystemExit):
        app.run_tui()
    terminal.show_cursor.assert_called_once()
    terminal.leave_alt.assert_called_once()
    terminal.close.assert_called_once()
