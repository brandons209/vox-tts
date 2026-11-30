from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from vox_serve.schemas import (
    SPEED_MAX,
    SPEED_MIN,
    InputTooLong,
    SpeechRequest,
    error_body,
    has_speech,
    validate_input,
)
from vox_serve.settings import Settings

# -- request schema --------------------------------------------------------


def test_defaults() -> None:
    body = SpeechRequest(input="hello")
    assert body.model is None
    assert body.voice is None
    assert body.response_format is None
    assert body.speed == 1.0
    assert body.seed is None


@pytest.mark.parametrize(
    ("given", "expected"),
    [(0.1, SPEED_MIN), (0.25, 0.25), (1.5, 1.5), (4.0, 4.0), (99.0, SPEED_MAX)],
)
def test_speed_is_clamped_not_rejected(given: float, expected: float) -> None:
    """Home Assistant lets users type a speed; a 422 would be unhelpful."""
    assert SpeechRequest(input="hi", speed=given).speed == expected


def test_instructions_are_accepted_and_ignored() -> None:
    body = SpeechRequest(input="hi", instructions="speak warmly")
    assert body.instructions == "speak warmly"


def test_unknown_fields_are_dropped_rather_than_rejected() -> None:
    body = SpeechRequest.model_validate({"input": "hi", "stream_format": "sse", "extra": 1})
    assert body.input == "hi"
    assert not hasattr(body, "stream_format")


def test_input_is_required() -> None:
    with pytest.raises(ValidationError):
        SpeechRequest.model_validate({"voice": "alter"})


# -- input validation ------------------------------------------------------


def test_validate_input_strips() -> None:
    assert validate_input("  hello  ", 100) == "hello"


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_input_is_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        validate_input(text, 100)


@pytest.mark.parametrize("text", ["\u200b", "\ufeff", "\u0301", "\u200b  \ufeff"])
def test_input_of_nothing_visible_is_rejected(text: str) -> None:
    """`strip()` keeps a zero-width space, a BOM and a combining mark."""
    with pytest.raises(ValueError, match="must not be empty"):
        validate_input(text, 100)


def test_has_speech_ignores_invisible_characters() -> None:
    assert not has_speech("")
    assert not has_speech("\u200b\t \u3000")
    assert has_speech("he\u200bllo")
    assert has_speech("\u4e2d")


def test_length_limit_is_inclusive() -> None:
    assert validate_input("x" * 10, 10) == "x" * 10
    with pytest.raises(InputTooLong) as exc:
        validate_input("x" * 11, 10)
    assert exc.value.length == 11
    assert exc.value.limit == 10


def test_error_body_shape() -> None:
    body = error_body("nope", param="voice", code="bad")
    assert body == {
        "error": {
            "message": "nope",
            "type": "invalid_request_error",
            "param": "voice",
            "code": "bad",
        }
    }


# -- settings --------------------------------------------------------------


def test_defaults_need_no_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(__import__("os").environ):
        if key.startswith("VOX_"):
            monkeypatch.delenv(key)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.host == "0.0.0.0"
    assert settings.port == 8080
    assert settings.models_dir == Path("/models")
    assert settings.default_format == "mp3"
    assert settings.max_queue == 4
    assert settings.seed is None
    assert settings.api_key_set == frozenset()


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOX_PORT", "9000")
    monkeypatch.setenv("VOX_MODELS_DIR", "/srv/models")
    monkeypatch.setenv("VOX_HALF", "false")
    monkeypatch.setenv("VOX_SEED", "1337")
    monkeypatch.setenv("VOX_REQUEST_TIMEOUT_S", "12.5")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.port == 9000
    assert settings.models_dir == Path("/srv/models")
    assert settings.half is False
    assert settings.seed == 1337
    assert settings.request_timeout_s == 12.5


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", frozenset()),
        ("one", frozenset({"one"})),
        (" one , two ,, ", frozenset({"one", "two"})),
    ],
)
def test_api_keys_parsing(raw: str, expected: frozenset[str]) -> None:
    assert Settings(api_keys=raw).api_key_set == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", {}),
        ("a=b", {"a": "b"}),
        (" a = b , c=d ", {"a": "b", "c": "d"}),
        ("broken,a=b", {"a": "b"}),
        ("a=", {}),
    ],
)
def test_alias_parsing(raw: str, expected: dict[str, str]) -> None:
    assert Settings(model_aliases=raw).alias_map == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", {}),
        ("a=/venv/a/bin/python", {"a": "/venv/a/bin/python"}),
        (" a = /venv/a , b=/venv/b ", {"a": "/venv/a", "b": "/venv/b"}),
        ("broken,a=/venv/a", {"a": "/venv/a"}),
        ("a=", {}),
    ],
)
def test_backend_python_parsing(raw: str, expected: dict[str, str]) -> None:
    settings = Settings(backend_python=raw)
    assert settings.backend_python_map == expected
    first = expected.get("a")
    assert settings.backend_python_for("a") == first
    assert settings.backend_python_for("unset") is None


@pytest.mark.parametrize(("field", "value"), [("port", 0), ("port", 70000), ("max_input_chars", 0)])
def test_out_of_range_values_are_rejected(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_backend_options_carry_what_the_backend_needs() -> None:
    settings = Settings(idx_root=Path("/opt/index-tts"), idx_checkpoints=Path("/ckpt"), half=False)
    options = settings.backend_options("cuda:0")
    assert options["idx_root"] == Path("/opt/index-tts")
    assert options["checkpoints_dir"] == Path("/ckpt")
    # The device is the worker's, not the settings', so each worker is told which
    # card it owns.
    assert options["device"] == "cuda:0"
    assert options["is_half"] is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", [("0", None)]),
        ("0,1", [("0", None), ("1", None)]),
        (" 0 , 0 ,1@model_b ", [("0", None), ("0", None), ("1", "model_b")]),
        ("cpu", [("cpu", None)]),
        ("1@indextts", [("1", "indextts")]),
    ],
)
def test_worker_specs_parse(raw: str, expected: list[tuple[str, str | None]]) -> None:
    specs = Settings(workers=raw).worker_specs
    assert [(s.device, s.model) for s in specs] == expected


@pytest.mark.parametrize("raw", ["", "x", "-1", "0@", ",", "0,,1", "1@ ", "@x"])
def test_a_bad_worker_spec_is_reported_clearly(raw: str) -> None:
    with pytest.raises(ValueError, match="VOX_WORKERS"):
        specs = Settings(workers=raw).worker_specs
        assert specs


def test_a_nan_speed_is_rejected() -> None:
    """Clamping a NaN returns the NaN, which is not a speed at all."""
    with pytest.raises(ValidationError, match="speed must be a number"):
        SpeechRequest(input="hi", speed=float("nan"))


@pytest.mark.parametrize("given", [float("inf"), float("-inf")])
def test_an_infinite_speed_clamps_like_any_out_of_range_value(given: float) -> None:
    assert SpeechRequest(input="hi", speed=given).speed in (SPEED_MIN, SPEED_MAX)


@pytest.mark.parametrize("seed", [-1, -5, 2**63, 2**64])
def test_a_seed_outside_the_supported_range_is_rejected(seed: int) -> None:
    with pytest.raises(ValidationError):
        SpeechRequest(input="hi", seed=seed)


def test_the_endpoints_of_the_supported_seed_range_are_accepted() -> None:
    assert SpeechRequest(input="hi", seed=0).seed == 0
    assert SpeechRequest(input="hi", seed=2**63 - 1).seed == 2**63 - 1


def test_the_pinned_seed_setting_has_the_same_bounds_as_the_request() -> None:
    assert Settings(seed=2**63 - 1).seed == 2**63 - 1
    for bad in (-1, 2**64):
        with pytest.raises(ValidationError):
            Settings(seed=bad)
