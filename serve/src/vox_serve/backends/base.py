"""The contract every synthesis engine implements.

Deliberately small. A backend loads weights once and turns text plus a
reference set into audio. Everything else (voice resolution, queueing,
encoding, HTTP) lives outside it. Adding an engine means writing this
interface, not touching the service.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..manifest import ModelManifest, VoiceSpec

if TYPE_CHECKING:  # numpy is a backend dependency, not a package-wide one
    import numpy as np
    from numpy.typing import NDArray

    AudioArray = NDArray[np.float32]


class BackendError(RuntimeError):
    """Synthesis failed inside the engine."""


@dataclass(frozen=True)
class SynthRequest:
    """One utterance, fully resolved: no defaults left to apply."""

    text: str
    voice: VoiceSpec
    seed: int
    speed: float = 1.0
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SynthResult:
    """A whole utterance, or one fragment of one when streaming."""

    sample_rate: int
    samples: AudioArray  # mono, float32 in [-1, 1]


@runtime_checkable
class Backend(Protocol):
    """A loaded model that can synthesize speech.

    Implementations are not expected to be thread-safe; the service serializes
    calls to `synthesize`.
    """

    manifest: ModelManifest

    def load(self) -> None:
        """Load weights. Called once, off the event loop, before serving."""

    def retarget(self, manifest: ModelManifest) -> None:
        """Point this loaded engine at another bundle's fine-tuned checkpoints.

        Only ever called with a manifest the current one reports
        `can_retarget_to`, so an implementation may assume the engine and the
        base weights match, and swap the named files in place.

        Runs on the same worker thread as `synthesize`, ahead of the request
        that asked for it, so it cannot overlap a generation.
        """

    def synthesize(self, request: SynthRequest) -> SynthResult:
        """Blocking synthesis. Raises `BackendError` on failure."""

    def stream(self, request: SynthRequest) -> Iterator[SynthResult]:
        """Yield audio fragments as they are decoded.

        An engine with no incremental mode satisfies this with
        `yield self.synthesize(request)`: the caller gets one fragment and the
        service needs no capability check.
        """

    def cancel(self) -> None:
        """Ask the running synthesis to stop at the next fragment boundary.

        Called from another thread while `stream` runs, so an implementation
        must only set a flag, and clear it when the next `synthesize` or
        `stream` starts. A no-op is a valid implementation; the service treats
        cancellation as advisory and drains whatever is still coming.
        """

    def close(self) -> None:
        """Release processes and resources held by this backend.

        A no-op is a valid implementation: an in-process engine frees everything
        when it is dropped.
        """
