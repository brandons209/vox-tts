"""The balanced-cap search, which the server and the eval renderer now share.

The reference behaviour is the greedy packer the engine ships: fill each segment
to the budget, last one takes the remainder. `_FakeSplitter` reproduces that over
whitespace tokens, which is enough to exercise the search without the engine.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import pytest

from vox_serve.backends.segment import balanced_cap, preprocess


class _FakeSplitter:
    """Greedy packing over words, standing in for `split_text_by_tokens`.

    Splits on sentence-ish boundaries first, then packs those pieces up to the
    cap, the same shape as the engine's, so the same unevenness appears.
    """

    def __init__(self, text: str) -> None:
        self.pieces = [p.strip() for p in text.split("|") if p.strip()]

    def split(self, _processed: str, cap: int) -> list[str]:
        out: list[str] = []
        current: list[str] = []
        for piece in self.pieces:
            candidate = current + [piece]
            if current and self.length(" ".join(candidate)) > cap:
                out.append(" ".join(current))
                current = [piece]
            else:
                current = candidate
        if current:
            out.append(" ".join(current))
        return out

    @staticmethod
    def length(segment: str) -> int:
        return len(segment.split())


def cap_for(text: str, target: int, hard: int = 120) -> int:
    splitter = _FakeSplitter(text)
    return balanced_cap(
        text,
        split=splitter.split,
        token_len=_FakeSplitter.length,
        target=target,
        hard=hard,
    )


def segments_at(text: str, cap: int) -> list[int]:
    splitter = _FakeSplitter(text)
    return [_FakeSplitter.length(s) for s in splitter.split(text, cap)]


# A long line whose greedy split at the target is lopsided, which is the whole
# reason the search exists.
LOPSIDED = "|".join(["w " * 20, "w " * 19, "w " * 18])


def test_short_text_keeps_the_hard_cap():
    """One segment means nothing to balance, which is nearly every request."""
    assert cap_for("w w w", target=40, hard=120) == 120


def test_a_lopsided_split_is_evened_out():
    at_target = segments_at(LOPSIDED, 40)
    chosen = cap_for(LOPSIDED, target=40)
    evened = segments_at(LOPSIDED, chosen)

    assert len(evened) == len(at_target)
    assert max(evened) - min(evened) < max(at_target) - min(at_target)


def test_the_segment_count_is_never_changed():
    """The target picks the count; the search only moves the boundaries."""
    count = len(segments_at(LOPSIDED, 40))
    assert len(segments_at(LOPSIDED, cap_for(LOPSIDED, target=40))) == count


def test_the_chosen_cap_never_exceeds_the_target():
    assert cap_for(LOPSIDED, target=40) <= 40


@pytest.mark.parametrize("target", [30, 40, 50, 60])
def test_search_is_stable_across_targets(target: int) -> None:
    chosen = cap_for(LOPSIDED, target=target)
    assert len(segments_at(LOPSIDED, chosen)) == len(segments_at(LOPSIDED, target))


def test_an_already_even_split_is_left_alone():
    even = "|".join(["w " * 20, "w " * 20])
    assert segments_at(even, cap_for(even, target=40)) == segments_at(even, 40)


def test_a_nonpositive_target_falls_back_to_the_hard_cap():
    """A target of 0 or less is a broken manifest, not a smaller cap.

    Callers screen out 0 because it is falsy, so a negative would otherwise be
    returned unchanged and handed to the engine as its segment cap.
    """
    assert cap_for(LOPSIDED, target=0, hard=120) == 120
    assert cap_for(LOPSIDED, target=-5, hard=120) == 120


def test_an_empty_split_is_treated_as_a_single_segment():
    """`len(segments) < 2` catches the empty list before it reaches a division."""
    assert (
        balanced_cap("", split=lambda _p, _c: [], token_len=lambda _s: 0, target=40, hard=120)
        == 120
    )


def test_the_target_stands_when_no_cap_preserves_the_segment_count():
    """The floor can exceed the target only if `split` is not a greedy packer.

    Then the search range is empty and the target is returned, which is the cap
    that produced the segments in the first place.
    """
    erratic = balanced_cap(
        "a b c",
        # Two segments at any cap, but each token_len is huge, pushing the
        # search floor above the target.
        split=lambda _p, _c: ["a", "b"],
        token_len=lambda s: 500,
        target=40,
        hard=120,
    )
    assert erratic == 40


# -- the shared text pipeline ----------------------------------------------


class _FakeTextProcess:
    """Stands in for the engine's TextNormalizer."""

    clean_pattern = re.compile(r"[“”]")
    char_rep_map = {"“": '"', "”": '"'}

    @staticmethod
    def normalize(text: str) -> str:
        return text.replace("2", "two")


def run_preprocess(
    text: str,
    *,
    lang: str = "en",
    normalize: bool = True,
    segment_ja: Callable[[str], str] | None = None,
) -> str:
    return preprocess(
        text,
        text_process=_FakeTextProcess,
        apply_pron=lambda s: s,
        lang=lang,
        normalize=normalize,
        segment_ja=segment_ja,
    )


def test_the_english_path_normalises_and_lowercases():
    assert run_preprocess("Take 2 “now”") == 'take two "now"'


def test_normalisation_can_be_turned_off_per_bundle():
    """The backend reads this from the manifest; the renderer must honour it too."""
    assert run_preprocess("Take 2", normalize=False) == "take 2"


def test_a_language_outside_the_lists_is_left_alone():
    """Neither normalised nor lowercased, e.g. ko, which the engine skips."""
    assert run_preprocess("Take 2", lang="ko") == "Take 2"


def test_language_tags_are_re_uppercased():
    assert run_preprocess("<|en|> hello") == "<|EN|> hello"


# -- Japanese segmentation --------------------------------------------------


def kana_spaced(text: str) -> str:
    """A stand-in for the engine's segmenter: a space after each kana."""
    return re.sub(r"([ぁ-ヿ])", r"\1 ", text)


def test_ja_segments_after_pronunciation_and_before_retagging():
    """The order the engine's `infer_generator` uses, which changes the tokens."""
    seen: list[str] = []

    def apply_pron(s: str) -> str:
        seen.append(s)
        return s.replace("2", "ni")

    def segment(s: str) -> str:
        seen.append(s)
        return kana_spaced(s)

    out = preprocess(
        "<|ja|> あ2",
        text_process=_FakeTextProcess,
        apply_pron=apply_pron,
        lang="ja",
        segment_ja=segment,
    )
    # The segmenter sees the lowercased text with pronunciation already applied,
    # and the tag survives segmentation to be uppercased afterwards.
    assert seen == ["<|ja|> あ2", "<|ja|> あni"]
    assert out == "<|JA|> あ ni"


def test_ja_without_a_segmenter_is_an_error():
    """Silently skipping it would train and serve on text the engine never emits."""
    with pytest.raises(ValueError, match="segment_ja"):
        run_preprocess("あ", lang="ja")


def test_a_language_outside_the_segmented_set_ignores_the_segmenter():
    def segment(_s: str) -> str:
        raise AssertionError("must not run for en")

    assert run_preprocess("Take 2", lang="en", segment_ja=segment) == "take two"
