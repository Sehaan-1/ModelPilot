"""Tests for verify_session_version CLI version comparison.

Previously versions were compared via float('.'.join(v.split('.')[:2])), which
crashed with ValueError on letter-prefixed versions (e.g. 'v1.3.5') and
compared 1.30.0 equal to 1.3.x (both became float 1.3). Versions are now
parsed with packaging.version and compared as zero-padded release tuples.
"""
import pytest

import modelpilot.__main__ as cli_mod
from modelpilot.__main__ import verify_session_version


class _FakeRequestProcessor:
    def __init__(self, version, task_id="test-session"):
        self._version = version
        self._id = task_id

    def get_version(self):
        return self._version

    def get_id(self):
        return self._id


@pytest.fixture(autouse=True)
def _fixed_version(monkeypatch):
    # pin the "current" CLI version so tests do not depend on the real one
    monkeypatch.setattr(cli_mod, "__version__", "1.3.5")
    monkeypatch.setattr(cli_mod, "answer_yes", False)


def test_same_version_no_warning(capsys):
    verify_session_version(_FakeRequestProcessor("1.3.5"))
    assert "WARNING" not in capsys.readouterr().out


def test_v_prefixed_version_does_not_crash(capsys):
    # 'v1.3.5' previously raised ValueError in float(); it is a valid PEP 440 version
    verify_session_version(_FakeRequestProcessor("v1.3.5"))
    assert "WARNING" not in capsys.readouterr().out


def test_trailing_zero_versions_match(monkeypatch, capsys):
    # '1.3' and '1.3.0' are the same release; zero-padding must treat them as equal
    monkeypatch.setattr(cli_mod, "__version__", "1.3")
    verify_session_version(_FakeRequestProcessor("1.3.0"))
    assert "WARNING" not in capsys.readouterr().out


def test_1_30_not_equal_to_1_3(monkeypatch, capsys):
    # float('1.30') == float('1.3') used to hide this mismatch
    monkeypatch.setattr("builtins.input", lambda: "y")
    verify_session_version(_FakeRequestProcessor("1.30.0"))
    assert "WARNING" in capsys.readouterr().out


def test_patch_difference_warns(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda: "y")
    verify_session_version(_FakeRequestProcessor("1.3.0"))
    assert "1.3.0" in capsys.readouterr().out


def test_unparseable_stored_version_warns_without_crashing(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda: "y")
    verify_session_version(_FakeRequestProcessor("not-a-version"))
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "not-a-version" in out


def test_identical_unparseable_versions_match(monkeypatch, capsys):
    monkeypatch.setattr(cli_mod, "__version__", "dev-build")
    verify_session_version(_FakeRequestProcessor("dev-build"))
    assert "WARNING" not in capsys.readouterr().out


def test_user_decline_exits_cleanly(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda: "n")
    with pytest.raises(SystemExit) as exc:
        verify_session_version(_FakeRequestProcessor("1.2.0"))
    assert exc.value.code == 0
    assert "downgrade" in capsys.readouterr().out.lower()


def test_user_accept_continues(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda: "y")
    verify_session_version(_FakeRequestProcessor("2.0.0"))
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "2.0.0" in out


def test_answer_yes_skips_prompt(capsys):
    cli_mod.answer_yes = True
    try:
        # must not block on input()
        verify_session_version(_FakeRequestProcessor("2.0.0"))
    finally:
        cli_mod.answer_yes = False
    assert "WARNING" in capsys.readouterr().out
