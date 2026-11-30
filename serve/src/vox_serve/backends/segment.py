"""Choosing a segment cap that splits text evenly.

Its own module, and free of engine imports, so the training harness can reach
the exact search the server uses. A renderer that reproduced this logic instead
of calling it would drift from the deployment the moment either side changed.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Any

# Tags the engine re-uppercases after normalising, e.g. `<|en|>` -> `<|EN|>`.
_LANG_TAG = re.compile(r"<\|([^|]+)\|>")

# Languages the engine normalises, the wider set it lowercases, and the one it
# segments into morphemes. All three lists are the engine's, read off
# `infer_generator`, not choices of ours.
_NORMALISES = ("zh", "zhen", "en")
_LOWERCASES = ("ja", "zh", "zhen", "en")
_SEGMENTED = ("ja",)


def preprocess(
    text: str,
    *,
    text_process: Any,
    apply_pron: Callable[[str], str],
    lang: str,
    normalize: bool = True,
    segment_ja: Callable[[str], str] | None = None,
) -> str:
    """The engine's text pipeline, up to the point it splits.

    Duplicated from `infer_generator`, which only exposes it inline, and shared
    so the server and the evaluation renderer cannot disagree about it. They
    would otherwise agree only for English with normalisation on, which is every
    bundle today and no guarantee about the next one, and a difference here
    silently changes where the text gets cut.

    For `ja` the engine also segments the text into morphemes, which needs the
    engine's own processor, so `segment_ja` is required for that language.

    Counting tokens on the raw string would drift: normalisation expands numbers
    and lowercasing changes ids.
    """
    lang = lang.lower()
    text = text_process.clean_pattern.sub(lambda m: text_process.char_rep_map[m.group()], text)
    if normalize and lang in _NORMALISES:
        text = text_process.normalize(text)
    if lang in _LOWERCASES:
        text = text.lower()
    text = apply_pron(text)
    if lang in _SEGMENTED:
        if segment_ja is None:
            raise ValueError(
                "lang 'ja' needs segment_ja: the engine segments Japanese into morphemes "
                "and skipping that trains or serves on text it never produces"
            )
        text = segment_ja(text)
    return _LANG_TAG.sub(lambda m: f"<|{m.group(1).upper()}|>", text)


def balanced_cap(
    processed: str,
    *,
    split: Callable[[str, int], Sequence[str]],
    token_len: Callable[[str], int],
    target: int,
    hard: int,
) -> int:
    """The cap that cuts `processed` into the evenest segments.

    The engine's splitter is a greedy packer: it fills each segment to the
    budget and the last one takes the remainder, so a cap bounds the shape
    without controlling it. On a 92-token line a cap of 40 gives 39/38/19 while
    37 gives 26/37/33, and listening preferred the even one every time.

    So `target` picks the segment *count* and this searches downward for the cap
    that minimises the spread at that count. Text short enough for one segment
    is left alone, which is nearly every request.

    `processed` must already be through the engine's text pipeline. Counting
    tokens on the raw string would drift: normalisation expands numbers and
    lowercasing changes ids.
    """
    # A target of zero or less is not a smaller cap, it is a broken manifest.
    # Callers screen out 0 because it is falsy; a negative would otherwise be
    # returned as-is and handed to the engine as the segment cap.
    if target <= 0:
        return hard

    segments = split(processed, target)
    if len(segments) < 2:
        return hard

    total = token_len(processed)
    best, best_spread = target, None
    # Below total/count the packer cannot reach this many segments, so that is
    # the floor rather than 1.
    for cap in range(math.ceil(total / len(segments)), target + 1):
        lengths = [token_len(s) for s in split(processed, cap)]
        if len(lengths) != len(segments):
            continue
        spread = max(lengths) - min(lengths)
        if best_spread is None or spread < best_spread:
            best, best_spread = cap, spread
    return best
