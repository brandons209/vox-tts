"""The two rewrites that make chat-model output speakable.

The engine reads non-words literally, so a spelled-out laugh is mumbled and a
`*stage direction*` is spoken. Each case below is the spelling the engine needs.
"""

from __future__ import annotations

import pytest

from vox_serve.backends.nonverbal import speakable


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("haha", "ha ha"),
        ("Hahaha", "Ha ha ha"),
        ("HAHAHA", "Ha ha ha"),
        ("hahah", "ha ha"),
        ("HAHA", "Ha ha"),
        ("hahahahahaha", "ha ha ha ha"),
        ("hehehe", "heh heh heh"),
        ("Hehe", "Heh heh"),
        ("Hahaha!", "Ha ha ha!"),
        ("she said haha, loudly", "she said ha ha, loudly"),
        ("hahe", "hahe"),
        # The hyphen is a word boundary, so the laugh is split and the rest is kept.
        ("Haha-land", "Ha ha-land"),
    ],
)
def test_spelled_out_laughter_is_split_into_syllables(text: str, expected: str) -> None:
    assert speakable(text) == expected


def test_laughter_stops_at_four_units() -> None:
    assert speakable("hahahahahahahahaha") == "ha ha ha ha"
    assert speakable("hehehehehehe") == "heh heh heh heh"


@pytest.mark.parametrize(
    "text",
    [
        "ha",
        "he",
        "hah",
        "heh",
        "hear",
        "hello",
        "the",
        "ahead",
        "aha",
        "The haiku and the heater",
    ],
)
def test_real_words_are_left_alone(text: str) -> None:
    assert speakable(text) == text


def test_two_unit_heh_becomes_two_units() -> None:
    assert speakable("hehe") == "heh heh"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("*giggles*", "Hee hee!"),
        ("*laughing*", "Ha ha!"),
        ("*chuckles*", "Ha ha!"),
        ("*snicker*", "Ha ha!"),
        ("*giggles softly*", "Hee hee!"),
        ("*nods*", ""),
        ("*clears throat*", ""),
        ("*sighs*", ""),
        ("*smiling*", ""),
        ("*shock*", "shock"),
        # A trailing ellipsis is punctuation on the verb, not a word of its own.
        ("*sighs...*", ""),
        # Past the word cap the span is treated as emphasis, not a direction.
        ("*giggles softly and then some*", "giggles softly and then some"),
    ],
)
def test_stage_directions_become_a_sound_nothing_or_emphasis(text: str, expected: str) -> None:
    assert speakable(text) == expected


def test_emphasis_keeps_its_words() -> None:
    assert speakable("*really*") == "really"
    assert speakable("that was *so* good") == "that was so good"
    assert speakable("no *stars* here") == "no stars here"


def test_markdown_bold_is_emphasis() -> None:
    assert speakable("**bold**") == "bold"
    assert speakable("this is **very** fine") == "this is very fine"


@pytest.mark.parametrize("text", ["*", "**", "*nods", "nods*", "a * b", "a b *"])
def test_unbalanced_asterisks_are_left_alone(text: str) -> None:
    assert speakable(text) == text


def test_a_newline_inside_a_span_is_not_a_direction() -> None:
    assert speakable("*giggles\nsoftly*") == "*giggles\nsoftly*"


def test_removed_directions_leave_no_gaps() -> None:
    assert speakable("Okay *nods* .") == "Okay."
    assert speakable("Okay. *sighs* Fine.") == "Okay. Fine."
    assert speakable("*giggles* You caught me.") == "Hee hee! You caught me."
    assert speakable("  *waves*  ") == ""


def test_directions_are_handled_before_laughter() -> None:
    assert speakable("*giggles* hahaha") == "Hee hee! ha ha ha"
    # Words a direction sat next to are still seen by the laughter pass.
    assert speakable("*nods* haha") == "ha ha"


@pytest.mark.parametrize(
    "text",
    [
        "It is just past two in the morning.",
        "Two minutes, then the ferry leaves.",
        "Multi\nline\ntext.",
    ],
)
def test_plain_text_is_returned_unchanged(text: str) -> None:
    assert speakable(text) == text


def test_asterisks_with_space_inside_are_not_a_span() -> None:
    assert speakable("Two * three * four is twenty four.") == "Two * three * four is twenty four."
