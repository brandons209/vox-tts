"""Encoding synthesized audio into the formats OpenAI clients ask for.

Float-to-int16 conversion goes through libsndfile rather than being done by
hand, so a `pcm` response is sample-for-sample what the training renderer's
`soundfile` writes produce. That equality is what the deployment parity check
rests on.

No deliberate resampling: the model's rate is carried through. Opus is the one
exception, and it is not ours to make: the codec only runs at 48 kHz.

Encoding comes in two shapes. `encode` takes a finished utterance; `encode_stream`
takes fragments as the model decodes them, and is what lets a caller hear the
first clause before the last one exists.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from contextlib import suppress
from io import BytesIO
from typing import TYPE_CHECKING

import soundfile as sf

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import numpy as np
    from numpy.typing import NDArray

    AudioArray = NDArray[np.float32]

OPUS_SAMPLE_RATE = 48_000

CONTENT_TYPES: dict[str, str] = {
    "wav": "audio/wav",
    "flac": "audio/flac",
    "pcm": "audio/pcm",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
}

# format -> ffmpeg output arguments
_FFMPEG_ARGS: dict[str, list[str]] = {
    "mp3": ["-f", "mp3", "-codec:a", "libmp3lame", "-q:a", "2"],
    "opus": ["-f", "ogg", "-codec:a", "libopus", "-b:a", "96k"],
    "aac": ["-f", "adts", "-codec:a", "aac", "-b:a", "192k"],
}

SUPPORTED_FORMATS: frozenset[str] = frozenset(CONTENT_TYPES)

# Formats that can be written without knowing the total length in advance.
#
# `wav` and `flac` are the exceptions and they buffer. A streamed WAV would have
# to declare its size in a header written before any audio exists; ffmpeg's own
# answer is a 0xFFFFFFFF placeholder, which breaks any client that reads that
# length back and trusts it. FLAC could stream through ffmpeg, but the buffered
# FLAC comes from soundfile, and two encoders give two byte streams for one clip.
STREAMABLE_FORMATS: frozenset[str] = frozenset({"pcm", "mp3", "opus", "aac"})

# How much encoded audio to hand the client at a time. Only bounds the read
# size from ffmpeg; the fragment cadence is what actually paces the stream.
_STREAM_READ_BYTES = 8192


class AudioEncodeError(RuntimeError):
    """Encoding failed, usually a missing or unhappy ffmpeg."""


def content_type(response_format: str) -> str:
    try:
        return CONTENT_TYPES[response_format]
    except KeyError:
        raise AudioEncodeError(
            f"unsupported format {response_format!r}; supported: {sorted(SUPPORTED_FORMATS)}"
        ) from None


def encode(
    samples: AudioArray,
    sample_rate: int,
    response_format: str,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> tuple[bytes, str]:
    """Encode mono float32 samples. Returns the bytes and their content type."""
    mime = content_type(response_format)

    if response_format == "wav":
        return _soundfile(samples, sample_rate, format="WAV"), mime
    if response_format == "flac":
        return _soundfile(samples, sample_rate, format="FLAC"), mime
    if response_format == "pcm":
        return pcm_frames(samples, sample_rate), mime

    wav = _soundfile(samples, sample_rate, format="WAV")
    return _ffmpeg(wav, response_format, ffmpeg_bin=ffmpeg_bin), mime


def pcm_frames(samples: AudioArray, sample_rate: int) -> bytes:
    """Headerless little-endian int16: OpenAI's `pcm`, and what ffmpeg is fed.

    One conversion rule for both paths. libsndfile turns samples into int16
    here, so a streamed body and a buffered one are byte-identical rather than
    merely equivalent.
    """
    return _soundfile(samples, sample_rate, format="RAW", subtype="PCM_16", endian="LITTLE")


def ensure_streamable(response_format: str, *, ffmpeg_bin: str = "ffmpeg") -> None:
    """Raise now if this format cannot be streamed on this machine.

    Ordering, not duplication: the checks inside `encode_stream` do not run
    until the response body starts iterating, by which point the status line is
    already sent and a missing ffmpeg reads as a truncated download rather than
    a 400.
    """
    content_type(response_format)
    if response_format not in STREAMABLE_FORMATS:
        raise AudioEncodeError(
            f"{response_format!r} cannot be streamed; streamable: {sorted(STREAMABLE_FORMATS)}"
        )
    if response_format in _FFMPEG_ARGS:
        _require_ffmpeg(response_format, ffmpeg_bin)


async def encode_stream(
    chunks: AsyncIterator[tuple[AudioArray, int]],
    response_format: str,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> AsyncIterator[bytes]:
    """Encode audio fragments into `response_format` as they arrive.

    Takes `(samples, sample_rate)` pairs rather than a rate up front because the
    rate is only known once the first fragment exists, and the caller has it
    then anyway.
    """
    ensure_streamable(response_format, ffmpeg_bin=ffmpeg_bin)
    if response_format == "pcm":
        async for samples, rate in chunks:
            yield pcm_frames(samples, rate)
        return
    async for block in _ffmpeg_stream(chunks, response_format, ffmpeg_bin=ffmpeg_bin):
        yield block


async def _ffmpeg_stream(
    chunks: AsyncIterator[tuple[AudioArray, int]],
    response_format: str,
    *,
    ffmpeg_bin: str,
) -> AsyncIterator[bytes]:
    """Pipe fragments through one long-lived ffmpeg and relay what comes out.

    ffmpeg cannot start until the sample rate is known, so the first fragment is
    pulled before spawning it.
    """
    _require_ffmpeg(response_format, ffmpeg_bin)
    try:
        first, rate = await anext(chunks)
    except StopAsyncIteration:
        raise AudioEncodeError(f"no audio to encode as {response_format}") from None

    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        *_FFMPEG_ARGS[response_format],
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    # Bound to locals for the closure below; all three are pipes by construction.
    stdin, stdout, stderr = proc.stdin, proc.stdout, proc.stderr
    if stdin is None or stdout is None or stderr is None:  # pragma: no cover - PIPE above
        raise AudioEncodeError(f"ffmpeg gave no pipes encoding {response_format}")

    async def feed() -> None:
        """Write every fragment, then close stdin so ffmpeg flushes and exits."""
        try:
            stdin.write(pcm_frames(first, rate))
            async for samples, chunk_rate in chunks:
                stdin.write(pcm_frames(samples, chunk_rate))
                await stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass  # ffmpeg died; its exit code below is the real error
        finally:
            with suppress(BrokenPipeError, ConnectionResetError):
                stdin.close()

    feeder = asyncio.create_task(feed())
    try:
        while True:
            block = await stdout.read(_STREAM_READ_BYTES)
            if not block:
                break
            yield block
        await feeder
        if await proc.wait() != 0:
            detail = (await stderr.read()).decode("utf-8", "replace").strip()
            raise AudioEncodeError(
                f"ffmpeg failed encoding {response_format}: {detail or 'no stderr'}"
            )
    finally:
        # A client that hung up mid-stream leaves both of these running.
        feeder.cancel()
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()


def _require_ffmpeg(response_format: str, ffmpeg_bin: str) -> None:
    if shutil.which(ffmpeg_bin) is None:
        raise AudioEncodeError(f"{response_format} needs ffmpeg, but {ffmpeg_bin!r} is not on PATH")


def _soundfile(samples: AudioArray, sample_rate: int, **kwargs: str) -> bytes:
    buf = BytesIO()
    # WAV and FLAC default to PCM_16, which is also what the training
    # renderer's writes produce; leaving the conversion to libsndfile keeps
    # them identical.
    sf.write(buf, samples, sample_rate, **kwargs)
    return buf.getvalue()


def _ffmpeg(wav: bytes, response_format: str, *, ffmpeg_bin: str) -> bytes:
    _require_ffmpeg(response_format, ffmpeg_bin)
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-i", "pipe:0"]
    cmd += _FFMPEG_ARGS[response_format]
    cmd += ["pipe:1"]

    proc = subprocess.run(cmd, input=wav, capture_output=True)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip() or "no stderr"
        raise AudioEncodeError(f"ffmpeg failed encoding {response_format}: {detail}")
    return proc.stdout
