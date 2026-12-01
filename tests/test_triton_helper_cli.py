"""Tests for the Triton helper CLI argument parsing.

Regression: '--t-exit-on-error' used type=bool, so '--t-exit-on-error false'
parsed as bool("false") -> True and the flag could never be disabled from the
CLI. And even when disabled via the env override, the command builder dropped
falsy values, so tritonserver never received --exit-on-error=false and fell
back to its own default (true).
"""
import pytest

from modelpilot.engines.triton.triton_helper import (
    TritonHelper,
    _apply_env_overrides,
    _create_parser,
)


@pytest.mark.parametrize("text", ["false", "False", "0", "no", "off"])
def test_t_exit_on_error_can_be_disabled_from_cli(text):
    args = _create_parser().parse_args(["--t-exit-on-error", text])
    assert args.t_exit_on_error is False


@pytest.mark.parametrize("text", ["true", "True", "1", "yes", "on"])
def test_t_exit_on_error_enable_forms(text):
    args = _create_parser().parse_args(["--t-exit-on-error", text])
    assert args.t_exit_on_error is True


def test_t_exit_on_error_default_is_true():
    args = _create_parser().parse_args([])
    assert args.t_exit_on_error is True


def test_env_override_disables_flag():
    args = _create_parser().parse_args([])
    _apply_env_overrides(args, environ={"MODELPILOT_TRITON_T_EXIT_ON_ERROR": "false"})
    assert args.t_exit_on_error is False


def test_env_override_wins_over_cli():
    # existing precedence preserved: environment beats the command line
    args = _create_parser().parse_args(["--t-exit-on-error", "false"])
    _apply_env_overrides(args, environ={"MODELPILOT_TRITON_T_EXIT_ON_ERROR": "true"})
    assert args.t_exit_on_error is True


def test_env_override_unrelated_vars_ignored():
    args = _create_parser().parse_args([])
    _apply_env_overrides(args, environ={"SOME_OTHER_VAR": "false", "MODELPILOT_TRITON_UNKNOWN_ARG": "x"})
    assert args.t_exit_on_error is True


def test_triton_server_args_forward_explicit_false():
    cmd_args = TritonHelper._triton_server_args({
        "t_exit_on_error": False,
        "t_grpc_port": "9001",
        "t_http_port": None,
        "serving_id": "abc",
    })
    # an explicit False must be forwarded (omitting it would fall back to triton's default true)
    assert "--exit-on-error=false" in cmd_args
    assert "--grpc-port=9001" in cmd_args
    # unset and non-t_* args are skipped
    assert not any("http-port" in a for a in cmd_args)
    assert not any("serving" in a for a in cmd_args)


def test_triton_server_args_forward_true():
    cmd_args = TritonHelper._triton_server_args({"t_exit_on_error": True})
    assert cmd_args == ["--exit-on-error=true"]
