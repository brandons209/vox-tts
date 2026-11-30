"""Making non-verbal chat output speakable for the engine.

The engine reads text literally, so a spelled-out laugh comes out as one long
mumbled word and a `*stage direction*` is read aloud. Splitting laughter into
syllables makes it voice as laughter, and a direction becomes a sound, nothing,
or unmarked emphasis.
"""

from __future__ import annotations

import re
import string

# A direction is judged by its first word alone, so these are first-word lists.
# "clears" only ever heads "clears throat".
_LAUGHTER_SOUNDS = {
    "giggle": "Hee hee!",
    "giggles": "Hee hee!",
    "giggling": "Hee hee!",
    "laugh": "Ha ha!",
    "laughs": "Ha ha!",
    "laughing": "Ha ha!",
    "chuckle": "Ha ha!",
    "chuckles": "Ha ha!",
    "chuckling": "Ha ha!",
    "snicker": "Ha ha!",
    "snickers": "Ha ha!",
}
_ACTION_WORDS = frozenset(
    {
        "sigh",
        "sighs",
        "gasp",
        "gasps",
        "smile",
        "smiles",
        "smiling",
        "grin",
        "grins",
        "grinning",
        "wink",
        "winks",
        "nod",
        "nods",
        "blush",
        "blushes",
        "shrug",
        "shrugs",
        "wave",
        "waves",
        "hug",
        "hugs",
        "pout",
        "pouts",
        "beam",
        "beams",
        "clap",
        "claps",
        "bounce",
        "bounces",
        "twirl",
        "twirls",
        "hum",
        "hums",
        "clears",
        "coughs",
        "yawn",
        "yawns",
    }
)

# Two units minimum: one unit is the real words "ha" and "heh", which are left
# alone. A trailing "h" is the "hah" spelling, not a third unit.
_HA_UNITS = re.compile(r"\b((?:ha){2,}h?)\b", re.IGNORECASE)
_HE_UNITS = re.compile(r"\b((?:he){2,}h?)\b", re.IGNORECASE)

# Bold first, so the single-asterisk pass never sees half of a `**...**`. As
# in Markdown, the asterisks must hug the text, which leaves `2 * 3 * 4` alone.
_BOLD = re.compile(r"\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*")
_SPAN = re.compile(r"\*(?!\s)([^*\n]+?)(?<!\s)\*")

_MAX_LAUGH_UNITS = 4
_MAX_DIRECTION_WORDS = 4

_SPACES = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT = re.compile(r" +([.,!?;:])")


def _syllables(word: str, unit: str) -> str:
    """`Hahah` -> `Ha ha ha`: the unit repeated, capped, first letter kept."""
    core = word[:-1] if word[-1] in "hH" else word
    out = " ".join([unit] * min(len(core) // 2, _MAX_LAUGH_UNITS))
    if word[0].isupper():
        out = out[0].upper() + out[1:]
    return out


def _split_laughter(text: str) -> str:
    text = _HA_UNITS.sub(lambda m: _syllables(m.group(1), "ha"), text)
    return _HE_UNITS.sub(lambda m: _syllables(m.group(1), "heh"), text)


def _direction(match: re.Match[str]) -> str:
    inner = match.group(1)
    words = inner.split()
    if not words or len(words) > _MAX_DIRECTION_WORDS:
        return inner.strip()
    first = words[0].rstrip(string.punctuation).lower()
    if first in _LAUGHTER_SOUNDS:
        return _LAUGHTER_SOUNDS[first]
    if first in _ACTION_WORDS:
        return ""
    return inner.strip()


def _strip_directions(text: str) -> str:
    text = _BOLD.sub(_direction, text)
    return _SPAN.sub(_direction, text)


def _tidy(text: str) -> str:
    """Closes the gaps a removed direction leaves, and unmarks a stray space.

    Newlines are left alone: they separate the segments the caller splits on.
    """
    text = _SPACES.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return text.strip()


def speakable(text: str) -> str:
    """`text` with spelled-out laughter syllabified and directions handled.

    Directions go first: a replacement sound is already in syllables, and text
    a direction hid must still be seen by the laughter pass.
    """
    return _tidy(_split_laughter(_strip_directions(text)))
