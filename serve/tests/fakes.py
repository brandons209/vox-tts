"""A backend for the worker child to import, registered as `tests.fakes:ChildFake`.

Importable as `tests.fakes` because the tests put the `serve` directory on
`PYTHONPATH`; the child reaches it the same way an operator's out-of-tree
backend would.

`ChildFake` behaves like `conftest.FakeBackend` (a 0.25 s tone at 32 kHz,
`stream` yielding exactly three slices of it) with three texts that exercise
the child's failure modes, and one request parameter:

* `"crash"`: the process exits (code 3) mid-operation, as a segfault would.
* `"hang"`: `stream` sends one fragment then ignores cancellation forever.
* `"wedge"`: `synthesize` never returns and never yields, so no reply is sent.
* `"slow"`: `stream` sleeps between fragments and honours cancellation.
* `defaults={"hang_load": True}`: `load` never returns, so the child never
  answers its `load` request.
* `params={"echo_manifest": True}`: raises `BackendError(manifest.id)`. Raising
  the current manifest id is how a test sees which bundle the child's engine is
  pointed at, since the audio itself never changes.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from typing import Any

import numpy as np

from vox_serve.backends.base import Backend, BackendError, SynthRequest, SynthResult
from vox_serve.manifest import ModelManifest

SAMPLE_RATE = 32_000


def tone(seconds: float = 0.25) -> np.ndarray:
    t = np.linspace(0, seconds, int(SAMPLE_RATE * seconds), endpoint=False, dtype=np.float32)
    return (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class ChildFake(Backend):
    def __init__(
        self,
        manifest: ModelManifest,
        *,
        seconds: float = 0.25,
        fragments: int = 3,
        **_: Any,
    ) -> None:
        self.manifest = manifest
        self.seconds = seconds
        self.fragments = fragments
        self.retargets: list[str] = []
        self.cancelled = False
        self.loaded = False

    def load(self) -> None:
        if self.manifest.defaults.get("hang_load"):
            while True:  # never answers the load request
                time.sleep(0.05)
        self.loaded = True

    def retarget(self, manifest: ModelManifest) -> None:
        if manifest.id == "bad":
            raise RuntimeError("cannot retarget to 'bad'")
        self.retargets.append(manifest.id)
        self.manifest = manifest

    def close(self) -> None:
        pass

    def cancel(self) -> None:
        self.cancelled = True

    def synthesize(self, request: SynthRequest) -> SynthResult:
        self._probe(request)
        if request.text == "crash":
            os._exit(3)
        if request.text == "wedge":
            while True:  # sends no reply: the parent's op timeout has to fire
                time.sleep(0.05)
        return SynthResult(SAMPLE_RATE, tone(self.seconds))

    def stream(self, request: SynthRequest) -> Iterator[SynthResult]:
        self._probe(request)
        pieces = np.array_split(tone(self.seconds), self.fragments)
        if request.text == "crash":
            yield SynthResult(SAMPLE_RATE, pieces[0])
            os._exit(3)
        if request.text == "hang":
            yield SynthResult(SAMPLE_RATE, pieces[0])
            while True:  # ignores cancel(): only the op timeout stops it
                time.sleep(0.05)
        for piece in pieces:
            if self.cancelled:
                return
            time.sleep(0.2)
            yield SynthResult(SAMPLE_RATE, piece)

    def _probe(self, request: SynthRequest) -> None:
        if request.params.get("echo_manifest"):
            raise BackendError(self.manifest.id)
