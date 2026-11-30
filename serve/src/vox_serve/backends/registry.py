"""Backend name -> implementation.

A plain dict of lazy loaders. Importing this module must not import torch or
any engine: the name is needed to validate manifests long before a model is
constructed, and the test suite runs on a machine with no CUDA at all.

Adding an engine is one entry here plus one module next to this one.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any, cast

from ..manifest import ModelManifest
from .base import Backend


def _indextts() -> type[Any]:
    from .indextts import IndexTTSBackend

    return IndexTTSBackend


def _openai_upstream() -> type[Any]:
    from .openai_upstream import OpenAIUpstreamBackend

    return OpenAIUpstreamBackend


BACKENDS: dict[str, Callable[[], type[Any]]] = {
    "indextts": _indextts,
    "openai": _openai_upstream,
}

# Backends whose voices condition on a name handed to another server, so their
# bundles carry no reference audio and their manifests need no `primary`.
# Shipped backends only: spotting the class attribute on an operator backend
# means importing the operator's engine into every process that reads a
# manifest, which is what the lazy loaders above exist to avoid.
REFERENCE_FREE: frozenset[str] = frozenset({"openai"})


def register_backends(spec: Mapping[str, str]) -> None:
    """Add `name -> "module.path:ClassName"` entries to the registry.

    The import happens when the backend is built, not here, so registering
    never pulls in an engine. An operator backend may run inside the worker
    child, which is the only place its dependencies need to be installed.
    """
    for name, target in spec.items():
        name, target = name.strip(), target.strip()
        if not name or not target:
            continue
        existing = BACKENDS.get(name)
        if existing is not None:
            previous = getattr(existing, "vox_target", None)
            if previous is None:
                raise ValueError(f"backend {name!r} is built in and cannot be replaced")
            if previous == target:
                continue  # registering the same name and target is a no-op
            raise ValueError(f"backend {name!r} is already registered as {previous!r}")
        BACKENDS[name] = _lazy_loader(target)


def _lazy_loader(target: str) -> Callable[[], type[Any]]:
    module_name, sep, cls = target.partition(":")
    if not sep:
        raise ValueError(f"backend target {target!r} needs a ':ClassName'")

    def load() -> type[Any]:
        return cast("type[Any]", getattr(importlib.import_module(module_name), cls))

    load.vox_target = target  # type: ignore[attr-defined]
    return load


def known_backends() -> frozenset[str]:
    return frozenset(BACKENDS)


def create_backend(manifest: ModelManifest, options: Mapping[str, Any] | None = None) -> Backend:
    """Instantiate the backend a manifest asks for. Does not load weights."""
    try:
        loader = BACKENDS[manifest.backend]
    except KeyError:
        raise ValueError(
            f"unknown backend {manifest.backend!r}; available: {sorted(BACKENDS)}"
        ) from None
    backend_cls = loader()
    return backend_cls(manifest, **dict(options or {}))  # type: ignore[no-any-return]
