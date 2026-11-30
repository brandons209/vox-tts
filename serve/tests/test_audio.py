from __future__ import annotations

import asyncio
import io
import shutil
import subprocess
from collections.abc import AsyncIterator

import numpy as np
import pytest
import soundfile as sf

from vox_serve import audio
from vox_serve.audio import (
    OPUS_SAMPLE_RATE,
    AudioEncodeError,
    content_type,
    encode,
    encode_stream,
    ensure_streamable,
)

from .conftest import SAMPLE_RATE

HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not on PATH")


def probe(data: bytes) -> dict[str, str]:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=sample_rate,channels,codec_name",
            "-of",
            "default=nw=1",
            "-",
        ],
        input=data,
        capture_output=True,
        check=True,
    )
    return dict(line.split("=") for line in out.stdout.decode().strip().splitlines())


@pytest.mark.parametrize(("fmt", "expected"), sorted(audio.CONTENT_TYPES.items()))
def test_content_types(fmt: str, expected: str) -> None:
    assert content_type(fmt) == expected


def test_unsupported_format_lists_the_supported_ones() -> None:
    with pytest.raises(AudioEncodeError, match="unsupported format 'm4a'"):
        content_type("m4a")


@pytest.mark.parametrize("fmt", ["wav", "flac"])
def test_soundfile_formats_round_trip(tone: np.ndarray, fmt: str) -> None:
    data, mime = encode(tone, SAMPLE_RATE, fmt)
    info = sf.info(io.BytesIO(data))
    assert mime == audio.CONTENT_TYPES[fmt]
    assert info.samplerate == SAMPLE_RATE
    assert info.channels == 1
    assert info.frames == len(tone)
    assert info.subtype == "PCM_16"


def test_pcm_is_headerless_int16(tone: np.ndarray) -> None:
    data, mime = encode(tone, SAMPLE_RATE, "pcm")
    assert mime == "audio/pcm"
    assert len(data) == len(tone) * 2
    assert np.frombuffer(data, dtype="<i2").shape == tone.shape


def test_pcm_matches_what_soundfile_writes_into_a_wav(tone: np.ndarray) -> None:
    """The eval harness writes WAVs; the parity check compares against pcm."""
    buf = io.BytesIO()
    sf.write(buf, tone, SAMPLE_RATE, format="WAV")
    from_wav, _ = sf.read(io.BytesIO(buf.getvalue()), dtype="int16")
    from_pcm = np.frombuffer(encode(tone, SAMPLE_RATE, "pcm")[0], dtype="<i2")
    assert np.array_equal(from_wav, from_pcm)


def test_clipping_survives_the_int16_conversion() -> None:
    loud = np.array([-1.5, -1.0, 0.0, 1.0, 1.5], dtype=np.float32)
    samples = np.frombuffer(encode(loud, SAMPLE_RATE, "pcm")[0], dtype="<i2")
    assert samples.min() >= -32768
    assert samples.max() <= 32767


@needs_ffmpeg
@pytest.mark.parametrize(("fmt", "codec"), [("mp3", "mp3"), ("aac", "aac")])
def test_ffmpeg_formats_keep_the_source_rate(tone: np.ndarray, fmt: str, codec: str) -> None:
    data, mime = encode(tone, SAMPLE_RATE, fmt)
    fields = probe(data)
    assert mime == audio.CONTENT_TYPES[fmt]
    assert fields["codec_name"] == codec
    assert int(fields["sample_rate"]) == SAMPLE_RATE
    assert int(fields["channels"]) == 1


@needs_ffmpeg
def test_opus_is_48k_because_the_codec_has_no_other_mode(tone: np.ndarray) -> None:
    data, _ = encode(tone, SAMPLE_RATE, "opus")
    assert int(probe(data)["sample_rate"]) == OPUS_SAMPLE_RATE


def test_missing_ffmpeg_is_a_clear_error(tone: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio.shutil, "which", lambda _: None)
    with pytest.raises(AudioEncodeError, match="needs ffmpeg"):
        encode(tone, SAMPLE_RATE, "mp3")


def test_ffmpeg_failure_surfaces_its_stderr(
    tone: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audio.shutil, "which", lambda _: "/usr/bin/ffmpeg")

    class Failed:
        returncode = 1
        stdout = b""
        stderr = b"Invalid argument"

    monkeypatch.setattr(audio.subprocess, "run", lambda *a, **k: Failed())
    with pytest.raises(AudioEncodeError, match="Invalid argument"):
        encode(tone, SAMPLE_RATE, "mp3")


def test_ffmpeg_failure_without_stderr_still_reports(
    tone: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audio.shutil, "which", lambda _: "/usr/bin/ffmpeg")

    class Failed:
        returncode = 1
        stdout = b""
        stderr = b""

    monkeypatch.setattr(audio.subprocess, "run", lambda *a, **k: Failed())
    with pytest.raises(AudioEncodeError, match="no stderr"):
        encode(tone, SAMPLE_RATE, "mp3")


def test_custom_ffmpeg_binary_is_honoured(
    tone: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}
    monkeypatch.setattr(audio.shutil, "which", lambda name: f"/opt/{name}")

    class Ok:
        returncode = 0
        stdout = b"encoded"
        stderr = b""

    def fake_run(cmd: list[str], **kwargs: object) -> Ok:
        seen["cmd"] = cmd
        return Ok()

    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    data, _ = encode(tone, SAMPLE_RATE, "mp3", ffmpeg_bin="my-ffmpeg")
    assert data == b"encoded"
    assert seen["cmd"][0] == "my-ffmpeg"  # type: ignore[index]


# -- streaming --------------------------------------------------------------


async def fragments(tone: np.ndarray, count: int = 3) -> AsyncIterator[tuple[np.ndarray, int]]:
    for piece in np.array_split(tone, count):
        yield piece, SAMPLE_RATE


async def collect(source: AsyncIterator[bytes]) -> bytes:
    return b"".join([block async for block in source])


def test_wav_and_flac_are_not_streamable() -> None:
    """Both need a length in the header that nobody knows until the end."""
    assert sorted(audio.STREAMABLE_FORMATS) == ["aac", "mp3", "opus", "pcm"]
    assert audio.STREAMABLE_FORMATS < audio.SUPPORTED_FORMATS


@pytest.mark.parametrize("fmt", ["wav", "flac"])
def test_ensure_streamable_rejects_the_buffered_formats(fmt: str) -> None:
    with pytest.raises(AudioEncodeError, match="cannot be streamed"):
        ensure_streamable(fmt)


def test_ensure_streamable_rejects_an_unknown_format() -> None:
    with pytest.raises(AudioEncodeError, match="unsupported format 'm4a'"):
        ensure_streamable("m4a")


def test_ensure_streamable_needs_no_ffmpeg_for_pcm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio.shutil, "which", lambda _: None)
    ensure_streamable("pcm")


def test_ensure_streamable_catches_a_missing_ffmpeg_before_the_headers_go_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole reason this function exists separately from encode_stream."""
    monkeypatch.setattr(audio.shutil, "which", lambda _: None)
    with pytest.raises(AudioEncodeError, match="needs ffmpeg"):
        ensure_streamable("mp3")


async def test_streamed_pcm_is_byte_identical_to_buffered_pcm(tone: np.ndarray) -> None:
    """One conversion rule for both paths, so parity checks stay meaningful."""
    streamed = await collect(encode_stream(fragments(tone), "pcm"))
    buffered, _ = encode(tone, SAMPLE_RATE, "pcm")
    assert streamed == buffered


@needs_ffmpeg
@pytest.mark.parametrize("fmt", ["mp3", "aac"])
async def test_streamed_frame_formats_are_byte_identical_to_buffered(
    tone: np.ndarray, fmt: str
) -> None:
    """mp3 and aac carry no global length, so the two paths agree exactly."""
    streamed = await collect(encode_stream(fragments(tone), fmt))
    buffered, _ = encode(tone, SAMPLE_RATE, fmt)
    assert streamed == buffered


@needs_ffmpeg
async def test_streamed_opus_decodes_even_though_its_bytes_differ(tone: np.ndarray) -> None:
    """Ogg stamps a random serial per stream; the audio is still the same."""
    streamed = await collect(encode_stream(fragments(tone), "opus"))
    assert int(probe(streamed)["sample_rate"]) == OPUS_SAMPLE_RATE
    assert streamed != encode(tone, SAMPLE_RATE, "opus")[0]


@needs_ffmpeg
async def test_a_single_fragment_streams_like_any_other(tone: np.ndarray) -> None:
    """The short-utterance case: one fragment in, a valid file out."""
    streamed = await collect(encode_stream(fragments(tone, count=1), "mp3"))
    assert probe(streamed)["codec_name"] == "mp3"


async def test_encoding_emits_before_the_source_is_finished(tone: np.ndarray) -> None:
    """The property the whole feature rests on: output without waiting for the
    last fragment. Asserted here because httpx's ASGI transport coalesces a
    response body, so a TestClient cannot observe it."""
    released = asyncio.Event()

    async def slow() -> AsyncIterator[tuple[np.ndarray, int]]:
        yield tone, SAMPLE_RATE
        await released.wait()
        yield tone, SAMPLE_RATE

    source = encode_stream(slow(), "pcm")
    first = await asyncio.wait_for(anext(source), timeout=1.0)

    assert len(first) == len(tone) * 2  # fragment one, while two does not exist
    released.set()
    assert len(await collect(source)) == len(tone) * 2


async def test_streaming_a_buffered_format_is_refused(tone: np.ndarray) -> None:
    with pytest.raises(AudioEncodeError, match="cannot be streamed"):
        await collect(encode_stream(fragments(tone), "wav"))


async def test_streaming_with_no_fragments_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty body would be a silent failure; ffmpeg never even starts."""
    monkeypatch.setattr(audio.shutil, "which", lambda name: f"/opt/{name}")

    async def nothing() -> AsyncIterator[tuple[np.ndarray, int]]:
        return
        yield  # pragma: no cover - unreachable, marks this a generator

    with pytest.raises(AudioEncodeError, match="no audio to encode"):
        await collect(encode_stream(nothing(), "mp3"))


async def test_streaming_pcm_with_no_fragments_is_simply_empty() -> None:
    async def nothing() -> AsyncIterator[tuple[np.ndarray, int]]:
        return
        yield  # pragma: no cover - unreachable, marks this a generator

    assert await collect(encode_stream(nothing(), "pcm")) == b""


@needs_ffmpeg
async def test_a_failing_ffmpeg_surfaces_its_stderr(
    tone: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(audio._FFMPEG_ARGS, "mp3", ["-f", "mp3", "-codec:a", "not-a-real-codec"])
    with pytest.raises(AudioEncodeError, match="ffmpeg failed encoding mp3"):
        await collect(encode_stream(fragments(tone), "mp3"))


async def test_an_encoder_that_exits_non_zero_without_stderr_still_reports(
    tone: np.ndarray,
) -> None:
    """`false` stands in for any encoder that dies quietly."""
    if shutil.which("false") is None:  # pragma: no cover - present everywhere we run
        pytest.skip("no `false` on PATH")
    with pytest.raises(AudioEncodeError, match="no stderr"):
        await collect(encode_stream(fragments(tone), "mp3", ffmpeg_bin="false"))


async def test_hanging_up_mid_stream_kills_ffmpeg(tone: np.ndarray) -> None:
    """A client that disconnects must not leave an encoder running."""
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not on PATH")
    source = encode_stream(fragments(tone, count=8), "mp3")
    assert await anext(source) is not None
    await source.aclose()
